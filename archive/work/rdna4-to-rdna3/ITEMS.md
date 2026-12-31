# rdna4-to-rdna3 — item register

Every item is a **measurement followed by a decision**: an oracle declared up front, a kill switch, and a
recorded result (win or refutation).  Nothing here is in `patches/`; delivery block changes are a maintainer
decision.  Line numbers refer to the r690 tree (`~/llama.cpp` at `62296b893`).

## I0 — baselines and censuses on RDNA3

**Done (seed):** baseline `llama-bench` for the three packs on `fingon` gfx1100 (`README.md` §Seed baseline;
raw logs in `results/`).  **Done for NemoChonk on gfx1100 (2026-12-29, r692):** fresh r692 baselines
(MXFP4 pp512 552.40 / tg64 36.91; GSQ pp512 801.44 / tg64 52.68), greedy anchor `86 chars sha=03538c6bf922`
for both packs, and a mechanism census (routed exact MMB counts, dense MMB, sparse/filtered indexer, router
plain topk, RDNA4 fold declines); records `results/r692-nemochonk-i4-fusions-fingon.md` and
`r692-nemochonk-*-census-default.log`.  **Done for NemoChonk on gfx1151 (2026-12-29):** both packs are staged on `halo` under
`/llm/models/NemoChonk-Nano/95B-A7B-Preview/`; baseline text `86 chars sha=03538c6bf922` for both, combined I4
patch builds/fires/reads identical text, GSQ KLD `0.000000 / 100.000 %`, and GPU-resident timing is recorded in
`results/r692-nemochonk-i4-fusions-halo.md`.  **Open:** `halo` fresh baselines for the other packs
(Qwen4/Glimmer/Flash-Next), other packs' fresh census, and a scripted harness in `scripts/` once the arms
settle.

## I1 — QSA3 default ON for RDNA3_0 — SHIPPED in `v20-96585a55b-r692` (block `0012`)

* **RDNA4/RDNA3 state:** before r691 `fattn-qsa3.cu:783` accepted RDNA3_0/RDNA3_5/RDNA4 but `:801` declined
  RDNA3_0 unless `GGML_CUDA_QSA3=1`, on the strength of an older 2x RX 7900 XTX d64K measurement (`~13 %` slower
  than VEC).  RDNA3_5 and RDNA4 ran it by default; Qwen4's graph builds the packed F16 K/V only when
  `qsa3_op_supported` returns true (`qwen4exp.cpp:3488-3500`).
* **Fold on r691 (shipped in r692):** removes the `RDNA3_0 && qsa3_env != 1` rejection, keeps
  `GGML_CUDA_QSA3=0` as the kill switch (non-zero is a no-op kept for older scripts), updates the policy comment.
  Folded with `scripts/fold-into-blocks.py` onto published r691 (`1359f8081`, tip `e1581863d`), preserving
  seqpar's `0016`/`0019`; no new block/env/option/TODO.  Released as `v20-96585a55b-r692` (tree
  `527906a1f3115d23c46d4bb12416fec5a020eabd`, derived tip `e0e7ee1df`) together with the I3 fold.
* **Validation (gfx1100, Qwen4 GSQ-RCO-IQ3_S, q8_0 KV, ub512):** `GGML_CUDA_QSA3=1` vs default-off on r690 tree
  `62296b893`: pp4096 3453.2 -> 3681.0 (**+6.6 %**), pp16384 3378.0 -> 3713.0 (**+9.9 %**), pp32768 3326.9 ->
  3624.2 (**+8.9 %**), pp65536 3226.3 -> 3483.4 (**+8.0 %**), pp512 and tg128 flat.  Logs:
  `results/qwen4-gsq-fingon-qsa3-64k.md`.
* **Prefill-logit family-switch PASS** on r691 tree (`--kv q8_0 --ctx 8192 --chunks 10`, pin
  `ROCBLAS_USE_HIPBLASLT=0`, `--ab "GGML_CUDA_QSA3=0"`, `--candidate-env "GGML_CUDA_QSA3=1"`,
  `--allow-control-pass`): candidate **0.013602 / 94.786 %** vs same-kernel `-ub 256` control
  **0.015607 / 94.449 %** (base PPL 5.8650, control PPL 5.8730) — over absolute limits, no worse than the
  control on both metrics, PASS under §46 calibration.  Log: `results/r691-qsa-qsa3-kld-pass.log`.
* **Greedy text correction:** on tree `dc92f5d8`, q8_0 KV `prompts/prose-rdna-boosts.txt -n 16 --seed 42
  --temp 0` reads default/on **97 chars `sha=01bd36d716b0`** vs `GGML_CUDA_QSA3=0` **90 chars
  `sha=705847fd24a5`** (fresh-process repeats identical).  The earlier identical-text record in
  `results/qwen4-gsq-fingon-text-*.log` did not reproduce the enabled arm; a family switch over the absolute
  limits moves near-ties.  Logs: `results/r691-text-*.log`.  Investigation: chat logprobs show a 0.141-nat
  top-2 gap at token 13 (VEC `' RD'` -0.667 vs `' patch'` -0.808) and a 0.0016-nat gap at token 15; VEC at
  `-ub 1024` flips too (`952b74ae6b7b`).  A tested/refuted hi/lo F16-probability repair matched VEC op NMSE
  but did not move the text or KLD; residual is WMMA/block-order reduction, not probability rounding
  (`results/r691-qsa-flip-logprobs.txt`).
* **Op matrix / purity:** `test-backend-ops -o FLASH_ATTN_QSA` default on gfx1100 **53/53**
  (`results/r691-qsa-opmatrix-gfx1100.txt`); `gate-qsa-multiseq-purity.sh` on Qwen4 GSQ (shapes 4x4 / 2x512 /
  4x256 + shared, q8_0) **12 checks PASS, 0 HARD failures** (`results/r691-qsa-multiseq-purity.log`).
* **GQA-12 check (gfx1151 `halo`, Qwen3.8 Flash-Next GSQ-IQ3_XXS):** QSA3 on (default) pp4096
  791.1 / 794.6 t/s vs `GGML_CUDA_QSA3=0` 682.7 / 699.9 t/s (**+14..16 %**).  Log:
  `results/flashnext-gsq-halo-qsa3.md`.
* **Residuals / decision:** the old 2x RX 7900 XTX d64K loss cannot be re-measured on `fingon` (one
  served dGPU); a gfx1100 arm of Flash-Next is owed (70.62 GiB > 64 GiB host RAM).  Maintainer decision
  2026-12-29: default ON for RDNA3_0 to match the existing RDNA4/RDNA3_5 enablement, with the general QSA3
  fidelity/numeric policy to be revisited later.  **Folded and shipped in `v20-96585a55b-r692`** (block `0012`).
  **Close-out (R8, 2026-12-30):** the gfx1100 Flash-Next arm was completed in I9 (session 9, r697): it loads
  with `-ncmoe 48 -ot per_layer_token_embd.*=CPU --load-mode dio --lazy-mode on`, peak 46 GiB RAM / 0 swap,
  same anchor as halo `7a8734a9f1a6` (`results/r697-i9-flashnext-rdna3.md`) — the 70.62 GiB > 64 GiB bound was
  wrong.  Only the 2-device gfx1100 d64K arm remains, hardware-bound (one served dGPU; `wip/rdna3-residuals/` R7a).

## I2 — Qwen4 QSA/indexer parity on RDNA3

**Progress 2026-12-30 session 8 — COMPLETE experimentally (not folded; record `results/r696-i2-qsa-indexer-rdna3.md`, README §S12, patch `patches/2026-12-30-i2-qsa-indexer-rdna3.diff` sha256 `a4e94504…`):**
* **Decode crossover + dense shortcut:** gfx1100 always-QSA prefill after the QSA3 default (`LLAMA_QSA_DENSE_SHORTCUT`
  default OFF on RDNA3): Qwen4 GSQ q8_0 ub512 pp512/2048/4096/8192 **+2.20/+4.50/+2.10/+1.60 %**; family-switch
  KLD PASS under control calibration (`0.013591/94.857 %` vs control `0.015227/94.554 %`).  Decode crossover
  re-measured: dense always wins (+15.2..17.4 % vs forced sparse at 8K/16K/32K/64K), `1<<62` stands.
* **Fused-indexer 64 MiB threshold:** auto `LLAMA_QSA_SCORE_WMMA` threshold default 64 MiB → 0 (always fused) on
  RDNA3_0 since indexer4 WMMA is default ON; fused vs chain parity shallow/medium and +0.48/+0.61 % at 32K/64K;
  family-switch KLD PASS control-calibrated (`0.013430/94.894 %` vs `0.015209/94.545 %`).
* **`indexer_relu_sum`:** matcher fixed for the L2a chain (non-view `ggml_relu` before reshape + view-root
  matcher; fires on both gfx11); exact KLD `-0.000011/100.000 %`; RDNA3_0 A/B flat/slightly slower so admission
  reverted (RDNA3_5 keeps it); gap closed for gfx1100 by the fused-indexer default.
* **RDNA3_5 q8 dense decode indexer:** `q8_dense` decode/verify (`tokens<=8`) admits RDNA3/RDNA3.5 in
  `nemochonk.cpp`; halo NemoChonk GSQ decode +0.1..0.7 %; decode-width KLD ctx 2560 ub7 **0.000494/99.531 %**
  PASS absolute; halo GSQ text near-tie move documented.
* **Closed:** Q8_0-key WMMA4 breadth (r696 I5 B), RDNA4 `qsa_indexer_gfx12_*` (r680), `LLAMA_QSA_PREFILL_POOL`
  (r462 exact, flat; stays opt-in).  Validation: `LIGHTNING_INDEXER` 374/374 both; shlib 16/16 + faults clean
  both; boxes restored clean r696.  **No open I2 sub-items remain.**

Sub-items (each independent; measure before touching):

1. **Decode crossover policy.** `qwen4exp.cpp:3616` makes `qsa_dense_decode_until = 1<<62` on everything except
   gfx1151 (32K): on gfx1100 QSA dense decode is used at every depth.  `LLAMA_QSA_DENSE_SHORTCUT` (`:3594`) is
   also default-on for gfx1100, so prefill below the selection width stays dense.  Re-measure both on gfx1100
   (this overlaps `wip/rdna4-decode-survey/` I4, which targets the RDNA4 constant); a change is one constant
   plus a record.
2. **Fused 4-head indexer policy / Q8_0 keys.** `lightning-indexer.cu:1203-1232`: **r696 SHIPPED** the RDNA3_0
   WMMA4 default-ON flip (`GGML_CUDA_LIGHTNING_INDEXER4_GFX1100=0` kill switch), gfx11 Q8_0-key WMMA4 arm and
   the gfx11 derived-mask branch (`r696-i5-indexer4-gfx1100` / `r696-i5-nemochonk-sparse-indexer-rdna3`);
   remaining I2: Qwen4 deep-context 64 MiB threshold policy (`qwen4exp.cpp`), RDNA4 `qsa_indexer_gfx12_*`
   parity (already shipped r680), RDNA3_5 q8 dense decode indexer.
   `qwen4exp.cpp:3153-3156` additionally requires `score_bytes > 64 MiB` before using the fused op on RDNA3_0.
   The one-line Q8_0-key pilot (`patches/2026-12-29-q8-indexer-wmma4.diff`) measured **flat** on Qwen4
   (README §S2) — closed for Qwen4; the RDNA4 derived-mask form and the `indexer_relu_sum` fusion
   (`indexer-score.cu:884`, currently `RDNA3_5` only) remain open.
3. **`indexer_relu_sum` fusion** fuses the unfused `relu + head-sum` chain on gfx1151 only; with the fused
   `ggml_lightning_indexer` off on gfx1100 (below the 64 MiB gate) the chain runs unfused there too.  The kernel
   (`idx_relu_sum_f32`, `indexer-score.cu:785-920`) is a plain F32 reduce; extend the arch condition and A/B.
4. **Prefill pool/fused score** (`LLAMA_QSA_PREFILL_POOL`, default off; fused score/default cache are on
   `n_tps <= 8`) — low priority, already documented as flat on delivery shapes.

## I3 — exact routed-expert INT8-WMMA IQ / k-quant kernels on gfx11 (highest-value port)

**Progress 2026-12-29 — IQ/Q2_0 family SHIPPED in `v20-96585a55b-r692` (block `0016`), validated on gfx1100 + gfx1151:** the gfx11 routed
exact INT8-WMMA harness in `mmb.cu` (`mmb_routed_exact_{gemm,glu}_kernel`) now serves `IQ3_S` (WTYPE 3),
`IQ3_XXS` (4), `Q2_0` (5), `IQ2_S` (6), `IQ2_XS` (7) and `IQ2_XXS` (8) in addition to `IQ4_NL`/`IQ4_XS`/`MXFP4`,
with per-type kill switches `GGML_CUDA_MMB_ROUTED_{IQ3S,IQ3XXS,Q20,IQ2S,IQ2XS,IQ2XXS}` (default ON).  The diff
also carries a required pool-LIFO fix in `ggml_cuda_mul_mat_id_mmb_glu` (hoist `mmb_q80_i8_activation` before
the plain pool temporaries).  Patch `patches/2026-12-29-routed-exact-iq-gfx11.diff`; record
`results/r692-routed-exact-iq-gfx11.md`; README §S5.  Shipped in r692: op matrix 27/27 (iq3_s), 14/14 (iq3_xxs),
79/79 (q2_0), 14/14 (iq2_s), 19/19 (iq2_xs), 88/88 (iq2_xxs) on both boxes with `GGML_CUDA_MMB_MIN_T=1`
(new kernels fire in the census); greedy text identical on/off (Qwen4 GSQ `01bd36d716b0`, Flash-Next
`7a8734a9f1a6`, NemoChonk GSQ `03538c6bf922`); prefill-logit KLD vs all-six-off `-0.000010 / 100.000 %`
(Qwen4 gfx1100) and `-0.000000 / 100.000 %` (Flash-Next gfx1151); `llama-batched-bench` Qwen4 S_PP
+1.6..+3.9 % / S_TG unchanged; `check-shlib-symbols.sh` clean; no GPU faults.  Performance: Qwen4 GSQ prefill
pp512 +3.3..+4.8 %, pp4096 +2.7..+4.3 %, pp16384 +3.5 %, pp32768 +3.2..+3.6 %, tg128 flat; Flash-Next
pp4096 **+15.4..+16.3 %**; NemoChonk GSQ fingon (host-expert) pp512 flat (I/O-bound, not a kernel verdict).
**Progress 2026-12-29 session 6 — SHIPPED in `v20-96585a55b-r696` (block `0016`):** the routed `Q4_K`/`Q5_K`/`Q6_K` work below was validated on the final tree (op matrix q4_K 181/181, q5_K 24/24, q6_K 24/24; fusion q4_K 170/170; Qwen4 Q4_K_S gfx1100 KLD exact `-0.000010 / 100.000 %`, Q4_K_M gfx1151 `0.000000 / 99.995 %`, text identical; no new env).  Record `results/r696-promotion.md`, numeric row `r696-routed-kquant-gfx11`.  Historical session-4 notes:

**Progress 2026-12-29 session 4 — routed k-quants (now shipped in r696):** the same gfx11 routed harness
now serves `Q4_K` (WTYPE 9), `Q5_K` (10) and `Q6_K` (11) in both `mmb_routed_exact_gemm_kernel` and
`mmb_routed_exact_glu_kernel`, matching the dense gfx11 `mmb_kquant_exact_gemm_kernel` arithmetic (DS4
`half2(d,sum)` activation for Q4_K/Q5_K, D4 float `d` + per-16 scales for Q6_K), with the routed activation
quantiser switch and existing descriptor/bounds/GLU paths.  No new env: `GGML_CUDA_MMB_ROUTED=0` disables the
routed path and `GGML_CUDA_MMB_TYPES=<csv>` excludes types for A/B.  Patch
`patches/2026-12-29-routed-kquant-gfx11.diff` (sha256 `44974976…`); record
`results/r692-routed-kquant-gfx11.md`; README §S8.  Validated on gfx1100 + gfx1151: op matrix q4_K 181/181,
q5_K 24/24, q6_K 24/24, fusion q4_K 170/170 both boxes; Qwen4 Q4_K_S/M greedy text identical on/off
(`03b1af935ca0` / `6eb2f35ba14d` fingon; `711e2772efd3` halo); prefill KLD exact vs stock `-0.000010/100.000 %`
(Q4_K_S), `-0.000000/99.993 %` (Q4_K_M fingon), `0.000000/99.995 %` (Q4_K_M halo); census q4k/q5k/q6k
firing; fingon Q4_K_S prefill +0.8..+2.4 %, tg128 flat; halo Q4_K_M pp512 +0.9..+2.8 %, pp2048 +0.5..+0.6 %,
pp4096 neutral/−1 %; batched S_PP +0.5..+3.5 %; shlib + GPU faults clean.
**Remaining I3 work:** gfx1151 big-tile tuning (pp4096 neutral/−1 % vs stock routed-compact MMQ) remains a residual; `IQ1_M` still uncovered on both arches (RDNA4 doesn't cover it either); gfx1100 Flash-Next arm still owed.  **Close-out (R8, 2026-12-30):** the gfx1100 Flash-Next arm was measured in I9 (session 9, r697 — `MUL_MAT_ID` 1805/1805, routed-compact MMQ fires for all 7 Flash-Next routed types, `mmid_512_10` +1.2..1.5 %; `results/r697-i9-flashnext-rdna3.md`); the remaining I3 items are the `R4` residuals in `wip/rdna3-residuals/`.
The shipped IQ/Q2_0 arm is documented in `DIAGNOSTIC.md` §10.12 / `ENVIRONMENT.md` §10.11 with numeric rows
`r692-routed-iq-gfx11` and `r692-routed-q20-rdna35`.

* **What RDNA4 has:** `mmq-moe-kq-f16.cu` (4,600+ lines) carries exact-integer Q8_1 x weight INT8-WMMA
  routed-expert kernels for:
  * k-quants `Q4_K / Q5_K / Q6_K` (fused gate+up+SwiGLU + J=32/J=64) — `mkqk_*`;
  * IQ/Q2_0 `IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS / IQ4_NL / Q2_0` — `mkqi_*`;
  * `Q5_0 / Q8_0` — `mkqi_iq128_*`;
  all guarded by `#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)` with gfx12 builtins
  (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`,
  `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12`) and selected in `mmq.cuh:1269` / `mmq.cu:1285` only for
  RDNA4.  They are bit-identical to stock routed MMQ (same Q8_1, integer codes and accumulation order).
* **What RDNA3 has instead:** `mmb.cu`'s routed exact path (`exact_gfx11`) serves only
  `IQ4_NL / IQ4_XS / MXFP4` (`mmb.cu:8504-8541`, `9065-9071`).  Every other routed expert type falls to stock
  MMQ/MMVQ.
* **Model coverage (counts from the local GGUF headers):**

  | pack | routed `ffn_{gate,up,down}_exps` types | RDNA4 exact | RDNA3 exact (MMB) |
  |---|---|---|---|
  | Qwen4 35B-A3B GSQ-RCO-IQ3_S | gate/up: IQ3_S x27, IQ3_XXS x7, IQ2_XXS/IQ2_XS/IQ2_S/IQ1_M x6, Q4_K x1; down: IQ3_S x37, IQ3_XXS x2, IQ2_S x1, Q4_K x1 | IQ3_S/IQ3_XXS/IQ2_S covered (IQ2_XXS/IQ2_XS/IQ1_M not) | IQ3_S/IQ3_XXS/IQ2_S/IQ2_XS/IQ2_XXS (r692) + Q4_K (experimental S8; file header has it, pp512 census 0 on this shape) |
  | Qwen4 35B-A3B UD-Q4_K_S / M / XL | S: gate/up Q4_K x32 + IQ4_XS x8 + Q5_K x1, down Q5_K x41; M: gate/up Q4_K x24 + Q5_K x9 + IQ4_XS x8, down Q5_K x33 + Q6_K x8; XL: gate/up Q4_K x24 + Q5_K x17, down Q5_K x17 + Q6_K x24 | all covered (`mkqk`) | **Q4_K/Q5_K/Q6_K covered experimentally (WTYPE 9..11, S8); IQ4_XS already exact** |
  | NemoChonk GSQ-RCO-IQ3_S | up: IQ3_S x21, IQ3_XXS x6, IQ2_XXS x1; down: IQ3_XXS x18, IQ3_S x4, IQ2_S x6 | IQ3_S/IQ3_XXS/IQ2_S covered | all routed tensors covered (IQ/Q2_0 shipped in r692) |
  | NemoChonk MXFP4 | up/down MXFP4 x28 each | RDNA4 grouped nmx path (own tail tiling) | MXFP4 covered (`exact_gfx11`), no tail tiling |
  | Qwen3.8 Flash-Next GSQ-IQ3_XXS | gate/up: IQ2_XS x10, IQ2_XXS x9, IQ3_S x13, IQ2_S x10, IQ3_XXS x6; down: IQ4_NL x18, Q2_0 x30 | IQ2_S/IQ3_S/IQ3_XXS/IQ4_NL/Q2_0 covered (IQ2_XS/IQ2_XXS not) | all routed tensors covered (IQ/Q2_0 shipped in r692, all 48 gate/up + Q2_0/IQ4_NL down) |

* **Port shape:** `mmb.cu:60-120` already carries the portable WMMA dispatch + fragment shims for gfx11 vs gfx12
  (`__builtin_amdgcn_wmma_*_w32` on RDNA3, `..._gfx12` on RDNA4; 16-byte `v4i` vs 8-byte `v2i` INT8 fragments).
  The port is mechanical per kernel family (fragment type/layout, lane mapping, intrinsic name, gfx11 lane
  aggregate), then a per-arch tile/J retune in `mmq.cuh` (`mmq_rdna3_5_id_get_J` has an `rdna4` flag today).
  Start with the IQ kernels for Qwen4 GSQ IQ3_S + NemoChonk GSQ IQ3_S (the largest reaching classes), then
  `mkqk` for Q4_K_XL, then Q5_0/Q8_0.
* **Oracle:** `test-backend-ops -o MUL_MAT_ID` and `-o MUL_MAT_FUSION` (full matrix on gfx1100/gfx1151), same-seed
  greedy text, prefill-logit A/B against stock MMQ (expected bit-identical: mean KLD 0.000000 / same-top-p
  100 %), MTP four-axis + `llama-batched-bench -npl 1,4,8`, coherence, `check-shlib-symbols.sh` (guarded arms).
* **Risk:** the gfx11 i8 fragment layout differs (accumulator row `2*e + hi` vs `8*hi + e`), so a silent wrong
  layout is an op-matrix failure, not a text failure; tune each family only after the op matrix passes.

## I4 — NemoChonk/Qwen4 RDNA4-only exact fusions → RDNA3

All of these are exact kernels verified bit-identical on RDNA4; the current gate is an arch policy rather than
a hardware requirement (plain HIP/C++ kernels, most already have env kill switches).  Port = relax the gate to
`RDNA3_0`/`RDNA3_5`, verify text + KLD, then A/B.  Group them so each group has one oracle and one census:

**Progress 2026-12-29 session 6 — SHIPPED in `v20-96585a55b-r696` (blocks `0007`/`0011`/`0012`/`0014`/`0016`/`0019`):** the session-1 + session-2 groups below were folded by last-touch with all existing kill switches kept; final-tree KLD vs all I4 RDNA3 switches off: gfx1100 `-0.000000 / 100.000 %`, gfx1151 `0.000000 / 100.000 %`; full evidence `results/r696-promotion.md`, numeric row `r696-nemochonk-i4-rdna3`.  The session-1/2 experimental notes below remain as the historical record.

**Progress 2026-12-29 (NemoChonk gfx1100, experimental; record `results/r692-nemochonk-i4-fusions-fingon.md`):**
four groups ported as `RDNA4` → `RDNA3 || RDNA4` gate relaxations and validated on `fingon` (text identical
MXFP4/GSQ/Qwen4, census firing, prefill KLD `-0.000000 / 100.000 %` PASS each, GPU faults clean):
**GDN front fold** (decode/verify/prefill; `patches/2026-12-29-nc-gdn-front-rdna3.diff`), **GDN tail fold**
(decode/verify/prefill; `...nc-gdn-tail-rdna3.diff`), **GDN conv+front fuse** (prefill; `...nc-gdn-conv-front-rdna3.diff`),
and **HC read-norm decode/prefill + tiny-K prerequisite** (`...nc-hc-norm-tinyk-rdna3.diff`; note decode/prefill
read-norm fires, `write_read_norm=0` and `ggml_cuda_hc_write` fused writes did not match on the host-expert graph
— root-cause owed; tiny-K differs from rocBLAS by 1–4 ulp but reads bit-identical to the actual gfx1100
`mm_small_k` baseline at the KLD/text points; `GGML_CUDA_TINY_K_MM=0` also disables `mm_small_k`).  Timing on
the host-expert stream: decode +3.2..8.1 % (GDN tail, HC folds; GDN front +0.4..3.9 %), prefill flat/noisy and
I/O-bound (conv+front not measurable there).  Reach checks: GDN direct store (`gdn-conv-store.cu`) did not fire
on NemoChonk (`GDN_CONV_DIRECT` served T=2) — reverted; FFN-act step-6 xsplit/up-act require the RDNA4 grouped
MXFP4 `nmx` path (inert while gfx1100 uses `exact_gfx11`), while the MMB `ffn_act_f32` fusion already runs on
RDNA3.  Combined diff `...nc-i4-fusions-rdna3.diff`.  **RDNA3.5 (`halo`, gfx1151) validated too:** the combined patch
builds on gfx1151, both NemoChonk packs read identical text on/off, all four censuses fire, GSQ KLD is
`0.000000 / 100.000 %` vs all-off, and GPU-resident timing is MXFP4 pp512 +3.5..4.4 % / tg64 +3.1 %, GSQ pp512
+6.6..7.6 % / tg64 +6.4..6.8 % (`results/r692-nemochonk-i4-fusions-halo.md`); the same `write_read_norm=0`
residual is present.  All are campaign patches only — not folded/committed.

**Progress 2026-12-29 session 2 (NemoChonk gfx1100 + gfx1151, experimental; records
`results/r692-nemochonk-i4-session2-{fingon,halo}.md`):** the remaining I4 groups were ported/assessed,
all backed up in `patches/2026-12-29-nc-*.diff` with a session-2 combined on top of the session-1 combined
plus a full r692 diff:
* **HC `write_read_norm=0` root cause:** MXFP4 `hc_*_mix` is BF16 (type 30), outside `tiny_k_ok`'s F32-src0
  contract; on GSQ/Q8_K_XL (F32 mix) the write/write+read folds fire (`76 fused writes, 76 with the read`).
  Pack-type reach gap, identical on RDNA4; not graph order/splits.
* **Norm narrow** (`...nc-norm-narrow-rdna3.diff`, no new env; STEP6 census extended with
  `NEMOCHONK_STEP6_RMS_NORM narrow/small_wide`): RDNA3 compiled/admitted; Qwen4 default narrow=30, halo
  NemoChonk default 96/tail-off 128; text identical; KLD `-0.000009/100 %` fingon Qwen4 and
  `0.000000/100 %` halo GSQ; halo pp512 flat.
* **gfx1151 GDN gate/beta + row folds** (`...nc-gfx1151-gdn-gb-rows.diff`): all listed `RDNA3_0 || RDNA4`
  gates admit RDNA3, q8gb rows use 2 warps on RDNA3_5; halo NemoChonk MTP row folds 32/32, Qwen4
  Q8_0+dflash2 q8gb 30 folded + 30 gather batches copied; text identical across switches.
* **mmvq decode folds** (`...nc-mmvq-folds-rdna3.diff`): GDN epi direct, row-concat cat/verify/cat2
  (RDNA3_5), verify band, GLU→Q8_1 mmid admit RDNA3; MXFP4 `gdn_epi: decode q8_0` and GSQ
  `row_concat_cat` fire on both boxes; text identical; halo tg1024 +1.1 % MXFP4 / +0.15..0.23 % GSQ.
  cat2 mixed + mmid mark not reached on NemoChonk (reach gap).
* **q/k/v direct + qkvz reorder** (`...nc-qkv-direct-qkvz-rdna3.diff`): dense types MXFP4 Q8_0/GSQ
  IQ3 (inert), Q8_K_XL BF16 (direct reachable), Qwen4 Q4_K_M Q8_0/Q5_K (reorder inert).  RDNA3 direct store
  requires BF16 dense exact MMB (`GGML_CUDA_MMB_BF16_DENSE=1`, T>=512); halo Q8_K_XL census fires at T=512,
  text identical, KLD `-0.000010/100 %`, pp512 +1.6..2.1 %.  qkvz reorder unreached on the tested packs.
* **Router+topk fold / shexp co-launch** (`...nc-router-shexp-rdna3.diff`): selection bias (`exp_probs_b`)
  supported, 512-expert F32 router T=1..4 admitted on RDNA3_0/RDNA3_5; NemoChonk 512 F32 T=1/2/4 now folded
  on both boxes, text identical, halo tg1024 +0.26 % MXFP4 / +0.35..0.58 % GSQ.  Co-launch still unreached on
  NemoChonk (shared down not adjacent to router — graph-order reach gap; arch/bias fixed).
* **FFN-act Q8_1 decode + xsplit** (`...nc-ffn-act-xsplit-rdna3.diff`): decode MMVQ Q8_1 admits RDNA3
  (stands down for MMB-served consumers), fires both packs/boxes, text identical, halo tg1024 +0.62 % MXFP4
  / +0.96..1.04 % GSQ.  xsplit admits RDNA3: fingon host-expert MXFP4 prefill 28/28 producers/consumers,
  630 MiB, KLD `-0.000000/100 %` PASS; halo GPU-resident has no split pair (0 producers).  Up-act epilogue
  stays dead (`(mode & 9) == 9`, mode is 0/1 in r692).
* **MMB MXFP4 tail/compact/up-act (assessed, not ported):** T=512 row buckets ~465–497 experts <32 rows,
  14–31 in 32–63, 0–11 in 64–95, 0–7 in 96–127 per layer; `compact_x`/`nmx_act` dead mode bits even on
  RDNA4; fixed exact_gfx11 BN=128/32 already covers; host-expert prefill I/O-bound.
* Validation: `check-shlib-symbols.sh` PASS both boxes, GPU journals clean, Qwen4/Flash-Next shared-code
  text checks identical (`711e2772efd3` Qwen4 Q8_0+dflash2, `705847fd24a5` Qwen4 GSQ halo).

| group | source / gate | kill switch | models |
|---|---|---|---|
| GDN front fold (decode / verify / prefill) | `try-fuse.cu:2295,2336` (front prefill `step5_nt`), `:2263` `nc_gdn_verify_ok` (2..4 tokens), kernel `unary.cu` | `GGML_CUDA_NC_GDN_FRONT`, `GGML_CUDA_NC_GDN_VERIFY`, `GGML_CUDA_FUSE_GDN_FRONT_PREFILL` | NemoChonk + Qwen4 GDN |
| GDN tail folds (decode/verify, prefill) | `try-fuse.cu:2625`, `norm.cu:2642` (`nc_gdn_tail_prefill`) | `GGML_CUDA_NC_GDN_TAIL`, `GGML_CUDA_GDN_TAIL_PREFILL` | NemoChonk + Qwen4 GDN |
| GDN conv + front fuse / direct store | `gdn-conv.cu:941,990` (`nc_gdn_conv_front`), `gdn-conv-store.cu:94` | `GGML_CUDA_GDN_CONV_FRONT_FUSE`, (check `gdn_store_enabled`) | NemoChonk (+Qwen4 GDN) |
| FFN-act Q8_1 decode + step6 xsplit + routed up-act epilogue | `try-fuse.cu:2404` (`ffn_act_q8_1`), `:2551` (xsplit requires `mxfp4_expert_mode & 1`), `:6075` (`nmx_up_act`, requires `mode & 9 == 9`), MMB `ffn_act_f32` is already RDNA3/RDNA4 | `GGML_CUDA_FFN_ACT_Q8_1`, `GGML_CUDA_MMB_ACT_Q8_XSPLIT` / `GGML_CUDA_FFN_ACT_BF16_PRODUCER`, `LLAMA_NEMOCHONK_MXFP4_EXPERT` | NemoChonk MXFP4/GSQ + Qwen4 FFN |
| HC read/write + RMS norm prefill | `norm.cu:2122` (`hc_read_norm_q8_1`), `:2375` (`hc_read_norm_prefill`), `try-fuse.cu:5851,5875`, alloc dep `ggml-cuda.cu:14330` | `GGML_CUDA_HC_READ_NORM`, `GGML_CUDA_HC_WRITE_READ_NORM`, `GGML_CUDA_FUSE_HC_PREFILL_NORM` | NemoChonk + Qwen4 HC |
| mmvq decode folds: GDN epi direct, row-concat cat, cat2 (Q6_K), GLU->Q8_1 mmid | `mmvq.cu:3980` (`direct_on`), `:4386` (`cat_on`), `:1691` (`cat2`), `:5009` (`glu_q8_1_mmid_ok`) | `GGML_CUDA_GDN_EPI_DIRECT`, `GGML_CUDA_MMVQ_ROW_CONCAT_CAT`, `GGML_CUDA_MMVQ_ROW_CONCAT_MIXED`, `GGML_CUDA_FUSE_GLU_Q8_1` | NemoChonk + Qwen4 decode/verify |
| router + shared-expert down co-launch | `try-fuse.cu:6578` (requires 512 experts — NemoChonk; Qwen4 has 256 so inert); `topk_moe` verify gating in I6 | `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN[_EXT]` | NemoChonk (512 experts) |
| NemoChonk q/k/v direct store + qkvz reorder | `try-fuse.cu:6167` (requires BF16 dense weights, so inert on MXFP4 Q8_0; check GSQ/BF16 packs), `ggml-cuda.cu:14822` (Q6_K only) | `GGML_CUDA_GDN_QKV_DIRECT`, `GGML_CUDA_GDN_QKVZ_REORDER` | NemoChonk BF16-dense / Qwen4 Q6_K |
| MMB routed MXFP4 tail-aware tiling / compact activation / xsplit | `mmb.cu:9065-9179`: `tail_tiles` (`:9144`), `compact_x` (`:9084`), `nmx_act` (`:9068`) are `nmx_rdna4` only; RDNA3's `exact_gfx11` runs fixed BN=128/32 | `GGML_CUDA_MMB_ROUTED_RDNA4` bits / `GGML_CUDA_MMB_ROUTED` | NemoChonk MXFP4 prefill |
| norm narrow form | `norm.cu:864` (`nmx_narrow4` RDNA4 only; RDNA2 has its own) | `GGML_CUDA_RMS_NORM_NARROW` | NemoChonk prefill |
| GDN merge gate/beta / verify GDN row folds (RDNA3_5 gap) | `gdn-conv.cu:1795,1934,2129`, `ggml-cuda.cu:13788` accept `RDNA3_0 || RDNA4` only; gfx1151 is not admitted | `GGML_CUDA_GDN_FRONT_GB[_ROWS]`, `GGML_CUDA_GDN_FRONT_Q8GB[_ROWS]` | Qwen4/NemoChonk verify on gfx1151 |

**Oracle per group:** same-seed greedy text (no `-lv`) with the group's switch on/off, the retailed census line
(`LLAMA_NEMOCHONK_STEP5/STEP6_CENSUS`, `GGML_CUDA_GDN_FRONT_*_LOG`, `GGML_CUDA_ROUTER_TOPK_LOG`, …) to prove it
fired, a prefill-logit point where the group moves numerics or a same-text exactness check for the ones already
recorded exact (each kernel's RDNA4 record is in `patches/README.md` / `WORKLOG.md`), and the relevant existing
gate (`gate-nemochonk-prefill.sh`, `gate-nemochonk-decode.sh`, `gate-host-pool.sh`, `gate-moe-residency-repro.sh`)
extended or run on gfx11.  **Do one group at a time**; grouping them hides which one broke text or cost
throughput.

## I5 — NemoChonk sparse attention + indexer RDNA4 gates → RDNA3

* **Direct sparse prefill** (`src/llama-graph.cpp:4186-4193`): `direct_sparse` requires
  `llama_dev_all_rdna4`; on RDNA3 NemoChonk builds a dense top-k mask (`build_top_k_mask`) and runs dense
  attention over the whole cache.  The backend selection also requires RDNA4:
  `fattn.cu:868` (`rdna4_wmma_prefill_sparse`, head 256 / ncols 8x8 / Q>8) and `:1829-1833` (prefer the
  sparse-compaction MMA kernel over sparse tile).  The sparse MMA template itself is in `fattn-mma-f16.cuh`
  (`use_sparse`); whether the head-256 instance compiles/behaves on gfx11 WMMA is the first experiment.
* **Q8_0 sparse tile decode** (`fattn-tile.cuh:1814` `use_sparse = q8_sparse && RDNA4 && Q<=8`;
  `fattn.cu:1853` `gqa_min` RDNA4 8 vs 12; `llama-graph.cpp:4071-4077` `tile_q8_sparse` RDNA4 only): on RDNA3
  NemoChonk's `LLAMA_NEMOCHONK_DECODE_SPARSE` path takes the `kv_rows` + compact-mask branch for q8_0 KV
  (`llama-graph.cpp:4144+`), while RDNA4 uses the sparse tile kernel.  Compare the two on gfx1100/gfx1151 at
  depth before porting; the r667 RDNA4 delta was +10..21 % vs dense.
* **Derived kq mask + dense-parts indexer** (`nemochonk.cpp:409-430` and `:445+` require
  `llama_hint_device_rdna4`; `lightning-indexer.cu:1224` derived mask, `:1231` Q8 keys, `qsa_indexer_gfx12_*`
  kernels): RDNA4 avoids materialising the packed mask and scores indexer keys with WMMA4; RDNA3 falls back to
  the filtered `lightning_indexer_top_k` path / generic score.  Port order: Q8_0 key WMMA4 + derived mask in
  `lightning-indexer.cu` (gfx11 WMMA4 already exists), then model gating, then dense-parts slicing.
* **Head-256 WMMA band decode/fetch-ahead** (`fattn-mma-f16.cuh:167-300` per-arch config rows, `:3454`
  `band_fetch_ahead` RDNA4 only, `:1055-1168`; `fattn-rdna-policy.cu:625` band predicate `RDNA4` only;
  `fattn.cu:1909` max-head cap RDNA3_0=256/RDNA3_5=320/RDNA4=576): Qwen4 dense decode (GQA 8, head 256) and
  NemoChonk (GQA 16, head 256) never take the RDNA4 band rows on RDNA3.  This is a tuning/dispatch port with a
  width-purity (`GREEDY-PURITY` §36) constraint; treat as I7 unless I5's sparse work precedes it.
* **Oracle:** `test-backend-ops -o FLASH_ATTN_EXT` (sparse/derived cases), `gate-nemochonk-prefill.sh` /
  `gate-nemochonk-decode.sh` on gfx11, NemoChonk text anchors (dense vs sparse family-switch KLD row from
  r656/r667), and long-context decode timing with heat pinned.

**Progress 2026-12-29 session 6 — SHIPPED in `v20-96585a55b-r696` (blocks `0012`/`0014`/`0016`):** I5 A+B were folded with the `GGML_CUDA_LIGHTNING_INDEXER4_GFX1100` default ON flip for RDNA3_0 (`=0` kill switch); full evidence `results/r696-promotion.md`, numeric rows `r696-i5-nemochonk-sparse-indexer-rdna3` / `r696-i5-indexer4-gfx1100`.  **I5 C was NOT promoted** (instrument only; backup kept).  The session-5 notes below remain historical.

**Progress 2026-12-29 session 5 — experimental (A+B now shipped in r696; C instrument only; record `results/r692-i5-sparse-and-indexer-rdna3.md`,
README §S9; patches `patches/2026-12-29-i5-*.diff`):**
* **Direct sparse prefill + head-256 sparse WMMA (A, recommended, validated gfx1100 + gfx1151):** the
  `direct_sparse` graph gate and `fattn.cu` head-256 sparse MMA admission/chooser preference now accept
  `gfx>=0x1100` (RDNA3/3.5) as well as RDNA4; the existing head-256 GQA-16 sparse MMA kernel compiles and
  runs on gfx11.  Census fires (`sparse FA census ... ncols1=8 ncols2=8 mask=0.0 MiB derived=1`), 8K/prose
  text identical and shared anchors unchanged, family-switch KLD PASS both boxes (fingon 0.001271/98.364 % vs
  control 0.001412/98.413 %; halo 0.001345/98.266 % vs 0.001377/98.242 %; combined halo 0.001282/98.486 % vs
  0.001377/98.242 %).  Perf: halo GPU-resident GSQ pp8192/16384/32768 +9.3..11.1 / +24.3..25.6 /
  +53.8..54.1 %, MXFP4 +9.7..10.9 / +27.9..29.1 / +58.0..59.0 %; fingon host-expert GSQ +2.9..3.0 /
  +12.2..12.7 / +32.6..32.9 %; combined halo +11.0 / +26.5 / +58.1 %.  Decode unchanged.  Patch
  `patches/2026-12-29-i5-direct-sparse-prefill-rdna3.diff` (sha256 `7cb8d15b…`).
* **Derived kq mask + dense-parts prefill indexer (B, recommended):** added the derived visibility branch
  (`cell_pos`/`tok_lo`/`tok_hi`) to the gfx11 WMMA4 `qsa_indexer_wmma16_keyreg` kernel, admitted derived +
  Q8_0 keys in `supports_indexer4` on RDNA3, and admitted RDNA3 in `nemochonk.cpp` `dense_parts`/`q8_dense`.
  On RDNA3_5 (`halo`) this is default-on via the existing indexer4 enablement; on RDNA3_0 (`fingon`) it stays
  behind existing `GGML_CUDA_LIGHTNING_INDEXER4_GFX1100=1` (flipping that default also moves Qwen4's F16
  indexer and is the separate I2 decision).  Census `NemoChonk indexer prefill: derived=1 tokens=8192 ...
  parts=16` fires, text/anchors identical (Qwen4/Flash-Next shared anchors unchanged), family-switch KLD
  PASS (fingon env-on 0.000583/98.828 % vs control 0.001385/98.364 %; halo default 0.001320/98.559 % vs
  control 0.001374/98.242 %).  Perf: halo GSQ pp8192/16384/32768 +1.0..1.2 / +1.0..1.3 / +2.2..2.8 %,
  fingon env-on +0.3..0.6 / +0.5..1.2 / +1.8..2.0 %.  Patch
  `patches/2026-12-29-i5-derived-indexer-rdna3.diff` (sha256 `add6f799…`); recommended combination A+B
  `patches/2026-12-29-i5-direct-sparse-and-derived-indexer-rdna3.diff` (sha256 `84dfdde8…`).
* **Q8_0 sparse tile decode (C, instrument only, NOT recommended):** decode-width sparse census fires and
  halo `tg256@d32768` is +0.56..0.77 % (8K flat +0.14 %), but 8K `-n 64` text moved and the halo
  decode-width family-switch KLD gate FAILED (candidate 0.001494/97.997 % vs control 0.001703/98.095 %,
  absolute 98.0 % floor missed by 0.003).  Patch `patches/2026-12-29-i5-q8-sparse-decode-rdna3.diff` (applies
  on A), kept as instrument.
* Validation: `LIGHTNING_INDEXER` op matrix 373/373 (fingon) + 374/374 (halo), `FLASH_ATTN_EXT` 8129/8129
  both boxes, `check-shlib-symbols.sh` 16/16 both, GPU journals clean; both boxes restored to clean r692 and
  rebuilt.  Remaining I5/I2: RDNA3_0 indexer4 default decision, RDNA3_5 q8 dense decode indexer,
  head-256 WMMA band decode/fetch-ahead rows, sparse thresholds at intermediate depths.

## I6 — MoE plumbing on RDNA3_0

**Progress 2026-12-30 session 7 — experimental (not folded; record `results/r696-i6-moe-plumbing-rdna3.md`, README §S11, patch `patches/2026-12-30-i6-moe-plumbing-rdna3.diff` sha256 `c1c87def…`):**
* **Routed-compact MMQ** — `mmq_routed_compact_arch_ok` admits RDNA3_0; `mmq_rdna3_id_iq_bands` gives RDNA3_0 the
  wide IQ bands too (RDNA3_5 keeps its measured plain path).  Qwen4 GSQ ub256 (routed-MMQ path) pp512 +0.45 % /
  pp2048 +0.68 %; census `compact_routed type=iq3_s J=16` on gfx1100 (temporary print removed) vs off under
  `GGML_CUDA_DISABLE_MMQ_ROUTED=1`.
* **`mm_ids_helper_512_10`** — admits RDNA3_0; helper-cost isolation on halo GPU-resident NemoChonk +0.28..0.83 % pp;
  census `mmid_512_10 fired n_tokens=512` on gfx1100 NemoChonk MXFP4; `GGML_CUDA_DISABLE_MMID_512=1` control.
* **512-expert / BF16-router topk-moe verify fold** — RDNA3 admission now admits BF16 routers (and F32 <=512 as
  before) on RDNA3_0+RDNA3_5; halo Flash-Next census `n_experts 512 T 1/2/3/4 bf16: folded` vs `plain topk`
  under `GGML_CUDA_ROUTER_TOPK_RDNA3_VERIFY=0` / `GGML_CUDA_ROUTER_TOPK=0`; Flash-Next tg128 +0.45 %.
* **Validation:** `MUL_MAT_ID` op matrix 1805/1805 both boxes; anchors unchanged (Qwen4 `01bd36d716b0`, NemoChonk
  `03538c6bf922`, Flash-Next `7a8734a9f1a6` plain+MTP); shlib 16/16 + GPU faults clean both; builds rc 0; both
  boxes restored clean r696 + rebuilt.  **Still open:** router+shexp co-launch graph-order reach (NemoChonk),
  gfx1151 Q8_0 down nwarps=2 packing if it arms.

* **Routed-compact MMQ** (`mmq.cuh:939-1046`, `:1226-1241`): `mmq_routed_compact_arch_ok` is
  `RDNA3_5 || RDNA4`; RDNA3_0 is excluded (the RDNA3_0 MMQ config table exists, but the compact routed tile
  enumeration was never enabled there).  Affects routed expert prefill for both families on the types that stay
  on MMQ (most of I3 until I3 lands, and ALWAYS for IQ2_XXS/IQ2_XS/IQ1_M).
* **`mm_ids_helper_512_10`** (`mmid.cu:489`): one 1024-thread block fast path for 512 experts / 10 used, gated
  `RDNA3_5 || RDNA4`.  NemoChonk is exactly 512/10; extending to RDNA3_0 is a one-condition change plus op
  matrix/timing.  (Qwen4 is 256/8, not covered.)
* **512-expert topk-moe** (`topk-moe.cu:306-316`): RDNA3_0 supports the fold only for F32 router and
  `x->ne[1] <= 256`; RDNA4 supports 512 experts and BF16 routers for T=1..4.  NemoChonk (512 experts, F32
  router) verify at T=2..4 lacks the fold on gfx1100.
* **Router + shared-expert down co-launch** (`try-fuse.cu:6578`, requires 512 experts): RDNA4-only; NemoChonk-only
  (Qwen4 has 256).  Bit-identical; port after I4's NemoChonk groups.  **I4 session-2 progress (2026-12-29):**
  the router+topk-moe fold now supports NemoChonk's `exp_probs_b` selection bias and 512-expert F32 T=1..4 on
  RDNA3_0/RDNA3_5 and fires on both boxes (`folded` replaces `plain topk`); the co-launch kernel admits RDNA3
  tables + bias, but on NemoChonk the shared down node is not adjacent to the router node in the graph, so
  the co-launch matcher still does not arm (graph-order reach gap; RDNA3_5 Q8_0 down nwarps=2 also needs
  co-launch packing if it ever arms there).
* **MMB routed MXFP4 tail tiling/xsplit** is in I4 (same source family as the RDNA4 grouped path).

## I7 — lower-priority decode/prefill tuning parity

**Progress 2026-12-30 session 10 + wrap-up — COMPLETE experimentally on r700, validated win env-wired and folded-ready (NOT folded; record `results/r701-i7-tuning-parity-rdna3.md`, README §S14):** the campaign branch was rebased onto r700 (`dcbe0a9a`) and then onto r701 (`origin/main` `865654e1`, branch anchor now `9a084159`; active I2/I6/I7/I9 backups still pass `git apply --check` on r701); r700 anchors re-captured; line refs re-located on r700.  **Wrap-up:** maintainer approved kill-switch env `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB` (2026-12-30; env-name approval only, not promotion); wired into `patches/2026-12-30-i7-mmvq-rdna35-verify-rpb5-noq8.diff` (updated sha256 `8b8518ce…`), default ON, `=0` restores the pre-E9c single-row launch for the RDNA3_5 `ncols_dst 5..8` non-Q8_0 shapes; host-only `calc_rows_per_block_weight_host` + template rpb=1 keeps host launch grid and device kernel in agreement (no `getenv` in device code), RDNA4/RDNA3_0 untouched; validated default/`=0` on halo (Glimmer npl8 TG 89.35/89.01 vs 66.10/65.63 t/s, Nemo GSQ 167.47/166.31 vs 160.03/160.32, npl4 flat; width probe PASS maxdiff 0 both arms; text anchors identical both arms; `MUL_MAT` 4132/4132) and fingon Qwen4 anchor `01bd36d716b0`; both boxes restored clean r700.  Decisions:
* **`mmvf.cu`:** `mul_mat_vec_f_vb` already refuted in session 9 (pointer only); F16 `ne11 <= 5` band closed — no F16 MUL_MAT weights in any campaign pack (Flash-Next's only F16 tensor is `ple_conv1d` [4,10240], a conv weight).
* **`mmvq.cu`/`mmvq.cuh`:** `MUL_MAT_ID` band already tuned/guarded on r700 (RDNA3 8-wide floor, `GGML_CUDA_DISABLE_MMVQ_MOE_BAND`); cat2 Q6_K already admits RDNA3_5 (fires Flash-Next halo `row_concat_cat2: iq4_xs + q6_K`), RDNA3_0 excluded by Q6_K 8-warp vs 1-warp config; **validated win: RDNA3_5 verify-width row-block rule at `ncols_dst 5..8`, non-Q8_0** (Glimmer npl8 TG **65.7→89.0 t/s (~+35 %)**, NemoChonk GSQ npl8 **+4.2 %**, Qwen4 flat, Flash-Next +0.8 %, npl4 flat; width probe PASS maxdiff 0; `MUL_MAT` 4132/4132; MTP four-axis Qwen4 halo healthy; patch `patches/2026-12-30-i7-mmvq-rdna35-verify-rpb5-noq8.diff`, now with approved env kill switch **`GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB`** default ON / `=0` off, sha256 `8b8518ce…`; default vs `=0` re-validated on halo and fingon — folded-ready, **NOT folded**); RDNA3_5 single-token `two_rows` refuted (Qwen4/Nemo/MXFP4 flat/negative).
* **`mmq.cu`/`mmq.cuh`:** small-M Q8_0 J=128→64 (`:377,:719`) refuted (Qwen4 halo pp2048 −1.1 %); few-row narrow-tile fallback (`:735`) mixed/refuted (Qwen4 −1.3..−1.4 %, Nemo MXFP4 +0.8..1.2 %); k-quant hipBLASLt route (`:1153` + `mm.cu`) blanket RDNA3 port refuted (gfx1100 Glimmer −7 %, gfx1151 Qwen4 −1.5 %, though Glimmer gfx1151 +14..16 % at ub2048 is a shape-scoped residual); `mmvq_extended_rows` RDNA3_0 reach probe found no quantized dense pair (only Nemo bf16 M=24) → closed unreachable.
* **`gated_delta_net.cu`:** default f32; `--act-type bf16` works via sequential GDN fallback on gfx11 and is neutral/faster on halo (pp512 875 vs 768–841, pp2048 1313–1353 vs 1276–1304, tg ~56); hi/lo is gfx12-WMMA opt-in only → closed, no port (`TODO` #507 tracking).
* **`hc-mix.cu`:** `hc_pipe` RDNA3_5 refuted (decode flat, pp flat/slightly worse); `exact_nw` RDNA3_0 narrow retune refuted (Qwen4 tg1024 −1.5 %); RDNA3_5 `exact_nw=2` matches its table and is left.
* **`norm.cu:864`:** narrow RMS norm verified default-ON on r700 (`narrow=110` fingon / `150` halo Qwen4, anchors unchanged) → closed.
* **`gdn-conv-store.cu:94`:** arch-gate reach probe on Qwen4/NemoChonk both boxes produced only `GDN_CONV_DIRECT T=2`, no `GDN_CONV_STORE` → closed unreachable on r700.
**No open I7 sub-items remain.** One validated win is env-wired (approved `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB`) and folded-ready awaiting the maintainer's fold decision; all other experiments backed up as instruments in `patches/README.md`.

* `mmvf.cu`: RDNA4-only `mul_mat_vec_f_vb` vector-block matvec (`:899`) and F16 band `ne11 <= 5` vs RDNA3
  `<= 3` (`:1615`; RDNA3/RDNA4_M `<= 3` at `:1612`).  Affects dense decode/verify for both families.
* `mmvq.cu` / `mmvq.cuh`: RDNA4 per-arch `MUL_MAT_ID` batch band (`:325`), cat2 Q6_K (`:1691`), and the RDNA4
  MMVQ shape tables vs RDNA3's tables (tune, do not copy).
* `mmq.cu` / `mmq.cuh`: RDNA4 J-selection rows (`:377`, `:719`, `:1153` k-quant hipBLASLt route, `:1271`
  `mmvq_extended_rows` is RDNA3_5/RDNA4 and excludes RDNA3_0).
* `gated_delta_net.cu:917-928`: BF16-qkv chunked kernel and opt-in hi/lo kernel are RDNA4-only; gfx11 has its own
  BF16 chunked file (`gated_delta_net_chunked_bf16_gfx11.cu`) but no hi/lo kernel.  Default is f32; only a
  concern for `--act-type bf16` (r685 cross-arch validation is TODO #507).
* `hc-mix.cu`: per-arch `exact_nw` defaults (RDNA4 `1/8`, RDNA3_5 `2`, RDNA3_0 `8`) and `hc_pipe`
  (`RDNA3_0 || RDNA4`) — retune for gfx1100/gfx1151 rather than port.
* `norm.cu:864` narrow RMS norm (RDNA4 only, RDNA2 has its own) — small NemoChonk prefill item, in I4.
* `gdn-conv-store.cu:94`: direct store of GDN conv/state into the concat (RDNA4 only) — check model reach and
  port with I4's GDN group.

## I8 — Glimmer 1.5 30B Q4_K_XL (dense Q4_K) and the Q4KW gfx11 port

* **Scope:** `/llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (`muse-glimmer`, 52
  dense layers, 32 q / 2 KV = GQA 16, head 128, 27.85 B params, all 418 weight tensors Q4_K, 14.60 GiB).
  `fingon` baseline (q8_0 KV, ub512, `-r 2`): pp512 1143.8, pp4096 1148.5, tg128 48.52 t/s.
* **Q4KW current design (Path B, layout-preserving prefill)** (`archive/work/q4kw-rdna4-general/`): eligible
  dense Q4_K/Q5_K/Q6_K `MUL_MAT`s above decode width (`T > 32`) read the original `block_q4_K`/`block_q5_K`/
  `block_q6_K` layout directly through FP16-WMMA prefill kernels with fused gate+up+SwiGLU and same-`src1`
  multi-projection; `T <= 32` stays on the untouched stock exact decode path.  There is no weight repack, no
  persistent activation cache and no decode change.  RDNA4 was promoted at r695 (default ON,
  `GGML_CUDA_Q4KW=0` kill switch; `T > 32` FP16-WMMA prefill, KLD PASS 0.000044/99.609 % on gfx1201) and
  gfx11 Q4_K prefill-only was promoted at r696 (opt-in default OFF, `GGML_CUDA_Q4KW=1`); see the progress
  notes below.
  * **Retired Path A (historical only):** the session-4 design was a lazy in-place 16-row Q4_K repack
    (`q4kw_tile`, `sizeof == 16 * sizeof(block_q4_K)`) plus pure-INT32 Q8_G256 WMMA decode, a 4 MiB activation
    cache and repack guards.  It was evaluated against Path B and retired on 2026-12-29 (`WORKLOG.md`
    261229.028); the kernel/mutex/sets, tile types, INT32 decode kernels, cache and hooks were removed from the
    snapshot.  `patches/2026-12-29-q4kw-prefill-optin.patch` is the historical Path A backup and is not the
    current design.  PR #690 proposed a separate RDNA3_0 repack scheme on the same retired approach; it was
    declined and archived at `archive/work/pr-690-q4k-strips-gfx11-r694/`.
  * **Port task (closed at r696):** the gfx11 Q4_K prefill-only Path B port (original layout, no repack, stock
    `T <= 32` decode, first-gen WMMA shims) shipped in `v20-96585a55b-r696` with credit/licensing
    (`third_party/ruuts/`, `CONTRIBUTORS.md`) and the multiple-of-16 weighted `MUL_MAT q4_K` fixture.  The
    remaining I8 residuals are gfx11 Q5_K/Q6_K breadth, routed/MoE Q4_K, and gfx11 retuning; RDNA3_5 vs
    RDNA3_0 tile differences were not split out.
  * **Progress 2026-12-29 session 6 — Q4KW gfx11 + gfx1151 MMQ_FEW_MULTI SHIPPED in `v20-96585a55b-r696`** (blocks `0007`/`0012`/`0016`): Q4KW gfx11 stays **opt-in default OFF** (`GGML_CUDA_Q4KW=1`; RDNA4 default ON unchanged), documented in HIGH-SPEED.md; ruuts MIT credit/NOTICE/third_party extended; weighted multiple-of-16 `MUL_MAT q4_K` fixtures present from r695 and pass 3/3 with census on both boxes; gfx1151 `MMQ_FEW_MULTI` one-line admit + gate 85 PASS.  Final evidence `results/r696-promotion.md`, rows `r696-q4kw-gfx11` / `r696-mmq-few-multi-gfx1151`.  Historical session-3 notes below:
  * **Progress 2026-12-29 (session 3, experimental; record `results/r692-q4kw-gfx11-port.md`, patches
    `patches/2026-12-29-q4kw-gfx11-prefill-only.diff` + `patches/2026-12-29-mmq-few-multi-gfx1151.diff`):**
    the first gfx11 port (repacked layout + WMMA decode, kept as `patches/2026-12-29-q4kw-gfx11-port.diff`
    instrument) gave prefill +14.6..16.3 % / +7.0..7.8 % but tg128 **-13.0 %** on gfx1100 (-3.3 % gfx1151);
    decode tuning plateaued at -7.3 %.  **Final gfx11 design is prefill-only over the original `block_q4_K`
    layout (no repack):** `T <= 32` runs the untouched stock exact decode path (tg128 parity both boxes), the
    FP16-WMMA prefill + fused SwiGLU read original blocks via `q4kw_w_hdr`/`q4kw_w_qs_half` (non-coop
    templates `<8,1,1,3>/<8,1,1,4>/<8,1,1,8>` and SwiGLU `<4,1,3>/<4,1,4>/<4,2,4>`), and
    `q4kw_rdna3_prefill_weight` guards only the prefill-competing fusions.  Census `Q4KW: gfx11 prefill-only:
    N Q4_K weight tensor(s) eligible (no repack)` (417 Glimmer, 12 Qwen4 GSQ).  Glimmer text identical on/off
    both boxes (`65 chars sha=ffae1bf513fd`); prefill family-switch KLD PASS — fingon `0.000396 / 99.022 %`
    (base PPL 7.8167), halo `0.000391 / 98.794 %` (base PPL 7.8227); **decode-width ub1 KLD exact** —
    fingon `0.000001 / 100.000 %`, halo `-0.000001 / 100.000 %`; ub32 `0.000000/100 %`, ub48 `0.000444`,
    ub64 `0.000415` PASS; Qwen4 GSQ control-pass `0.020691 / 94.412 %` vs control `0.024325 / 93.824 %`.
    Timing (2 interleaved rounds, `-r 1`): **fingon gfx1100 pp512 +14.7..15.0 %, pp2048 +15.3..15.6 %,
    pp4096 +15.5 %, tg128 parity (-0.1..-0.2 %)**; **halo gfx1151 pp512 +16.4..16.5 %, pp2048 +15.3 %,
    pp4096 +15.4..15.5 %, tg128 parity**.  Stays opt-in default OFF (lossy prefill family switch), documented
    in `HIGH-SPEED.md` per the maintainer instruction.  Historical session-3 residuals: credit/licensing
    (`third_party/ruuts/`, `CONTRIBUTORS.md`) and the multiple-of-16 weighted `MUL_MAT q4_K` fixture were
    closed at r696; the RDNA4 arm (Path B, no repack) was not re-measured in that session.  **Close-out (R8,
    2026-12-30):** the RDNA4 repacked-decode re-measure is superseded — Path A repack was retired at r700 (PR
    #690 declined) and Path B (layout-preserving, no repack) is the shipped RDNA4 design; residuals are in
    `wip/rdna3-residuals/` R3.
* **Other Glimmer RDNA4/gfx11 gaps:** the r690 Q4_K `2xint2` half-warp loader is the gfx12
  `MMQ_FEW_WMMA_NE == 2` branch (gfx11's mirrored fragment layout needs the full row in both half-warps, so
  it does not port as-is); **`GGML_CUDA_MMQ_FEW_MULTI` gfx1151 gap closed experimentally (2026-12-29,
  session 3):** one-line admit (`RDNA3 || RDNA4`), halo W16 logs `mmq_few_multi type=q4_K n=2 ncols=16/12`,
  text identical, op matrix 229/229, pp16 flat/noise; `scripts/gate-rdna-verify-step.sh` updated in this
  session to expect `mmq_few_multi` on gfx1151 (travels with the one-line patch fold).  Already covered on RDNA3_0: `fattn-prefill-rdna3` GQA-16 head-128 prefill/decode path
  (r638/r687) and dense Q4_K exact INT8-WMMA (`MMB_KQUANT_I8`, default on RDNA3, declined on RDNA4).
* **Oracle:** `test-backend-ops -o MUL_MAT` Q4_K / `FLASH_ATTN_EXT hsk=128` (the multiple-of-16 weighted
  `MUL_MAT q4_K` fixture exists from r695 and passes with the `Q4KW CENSUS` on both boxes),
  same-seed greedy text, prefill- and decode-width (`--ub 1`) KLD family-switch with control, width probe,
  MTP/DFlash four axes + `llama-batched-bench -npl 1,4,8`.

## I9 — Qwen3.8 Flash-Next GSQ-IQ3_XXS specifics

**Progress 2026-12-30 session 9 — COMPLETE experimentally (not folded; record `results/r697-i9-flashnext-rdna3.md`, README §S13; no new code, no new env/block/TODO):**

* **gfx1100 arm NOW REACHABLE:** `fingon` loads/runs with `-ngl 99 -ncmoe 48 -ot 'per_layer_token_embd.*=CPU'
  --load-mode dio --lazy-mode on -ctk q8_0 -ctv q8_0 -b/-ub 2048 -fa on -t 8` (`-lme auto` -> pinned mirror
  pool 40925 MiB / 100 % coverage, O_DIRECT fills; arena 42.6 % residency; PLE 26.8 GiB lazy, never resident;
  peak 46 GiB RAM / 0 swap; load ~33 s).  Anchor `82 chars sha=7a8734a9f1a6` == halo (plain + MTP-3); clean-r696
  baseline pp512 337.1/339.5, pp2048 1030.1/1033.4, tg128 45.70/45.37 (halo ref ~525 / ~881 / ~32.6-33.4).
  The seed "70.62 GiB > 64 GiB host RAM" assumption is refuted.
* **I9.1 BF16 router/HC/PLE:** RDNA4-only `c.bf16_dense` default REFUTED on RDNA3 (`GGML_CUDA_MMB_BF16_DENSE=1
  GGML_CUDA_MMB_BF16_MIN_T=33`: halo pp2048 880.6->735.0 -16.5 %, fingon 1031.7->965.9 -6.3 %, pp512 -3.4 %,
  hipBLASLt-on -13.5 %) -> not ported.  BF16 router 512-expert topk-moe fold = `plain topk` clean on both boxes,
  folded with the I6 scratch patch on `fingon` (tg128 +0.3..0.7 %, pp flat; halo +0.45 %).  BF16 HC:
  `gate-hc-fusions.sh` Flash-Next both boxes all 10 arms identical `4c3e25f4ca2b`, `[bf16-band320]` up census
  fires/stand-down silent, `LLAMA_HC_GATEMIX=2` BF16 fires 95 calls (default silent, policy), DSV4_HC_POST->RMS
  279 lines, faults clean (gate findings: pipe-census arm mis-calibrated for BF16-hc class; anchors need
  `SOFT_EXPECT=""`).  PLE conv `gate-ple-conv.sh` PASS both boxes (`a753000294c9`); PLE host-gather
  `gate-ple-advise-once.sh` halo PASS 13/13 (not reachable on fingon: 26.8 GiB resident PLE + 40.9 GiB pinned >
  57 GiB); lazy manager default on both boxes.
* **I9.2 q8_0 indexer keys/path:** indexer cache = `-ctk q8_0`; `LIGHTNING_INDEXER` 374/374 (q8 subset 30/30
  both), `INDEXER_FILL` 22/22, `INDEXER_TOPK` 14/14; text identical default/forced-fused/forced-chain
  `7a8734a9f1a6` both boxes; halo fused vs chain pp8192 +0.6 %, pp16384 +0.7 %, pp2048 flat; fingon noisy/flat.
  **No remaining RDNA3 gap.**
* **I9.3 512-expert / 10-used MoE plumbing:** routed exact MMB census identical both boxes (576 launches; iq4nl
  54, q20 90, iq3s 39, iq3xxs 18, iq2s 30, iq2xs 30, iq2xxs 27); `MUL_MAT_ID` per Flash-Next routed type
  19/19/88/27/14/14/22/79 both; with the I6 scratch patch on gfx1100: `mmid_512_10` fires (+1.2..1.5 % pp2048),
  routed-compact MMQ fires all 7 routed types J=16, BF16-router fold fires, and the main-model IQ4_NL
  shared-expert down **co-launches** (`1 co-launched, 0 declined`) — the session-7 graph-order reach gap was
  the BF16-router admission; clean r696's one decline was the MTP draft's Q8_0 shexp down via gfx1100
  `small_m=1` (residual).  Shared-expert tensors mixed-type (down IQ4_NL 18 / Q2_0 30; gate/up
  IQ4_XS/IQ3_S/Q4_K/Q5_K/Q6_K; scalar gate BF16 M=1).
* **I9.4 PLE + Q2_0 dense:** dense Q2_0 = the shared-expert down of 30 blocks, served by stock MMQ/MMVQ
  (`MUL_MAT q2_0` 85/85 both; `MUL_MAT bf16` 451/451; HC ops 148/148; `FLASH_ATTN_QSA` 53/53) — no RDNA4-only
  dense Q2_0 path, **no RDNA3 gap**.
* **I9.6 QSA3 GQA-12:** `gate-qsa-multiseq-purity.sh` on halo Flash-Next **GATE PASS 21/21** (6 shapes +
  shared, derived==mask bit-identical, census `derived_vis=1 multiseq=1`, 2x512/4x256 reach qsa3); gfx1100 arm
  of the probe unreachable (no host-expert flags), covered by Qwen4 gfx1100 12/12 + FLASH_ATTN_QSA 53/53.
* **Refuted candidate (instrument):** `mul_mat_vec_f_vb` gfx11 arch-gate relaxation
  (`patches/2026-12-30-i9-mmvf-vb-gfx11.diff`, sha256 `5ca672e6…`): text identical both boxes, halo pp flat,
  tg128 -0.6 %; the only eligible shapes (the two HC up projections) are served by the fused BF16 HC up kernel
  by default, so the port is unreachable — not promoted.

**No open I9 sub-items remain.**  Residuals/notes: the MTP draft's Q8_0 shared-expert down at T=1 on gfx1100
(`small_m=1`) does not co-launch; `gate-hc-fusions.sh` pipe-census/anchors on BF16-hc classes; `gate-ple-conv.sh`
counts an unserved iGPU card on `fingon`.

* **Model:** `/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/` (`qwen4exp`, 48 blocks, 24 q / 2 KV = GQA 12,
  head 256, 512 experts / 10 used, **BF16 routers**, GDN hybrid, QSA, HC, PLE, 70.62 GiB with
  `per_layer_token_embd.*=CPU`).  `halo` (gfx1151) loads it; `fingon` gfx1100 arm is owed (needs host-pool
  streaming or a larger host).  **Close-out (R8, 2026-12-30):** session 9 refuted this bound — the gfx1100 arm
  runs with `-ncmoe 48 -ot per_layer_token_embd.*=CPU --load-mode dio --lazy-mode on` (peak 46 GiB RAM / 0 swap,
  anchor `7a8734a9f1a6` == halo); see the I9 record below.
* **Items it exercises:** `I1` QSA3 GQA-12 prefill (measured on `halo`: on 791/795 vs off 683/700 t/s,
  +14..16 %); `I2` q8_0 indexer keys WMMA4 (RDNA4-only today) and QSA decode crossover; `I3` exact routed
  INT8-WMMA IQ/Q2_0 (gate/up IQ2_XS/IQ2_XXS/IQ3_S/IQ2_S/IQ3_XXS, down IQ4_NL/Q2_0); `I4` BF16 HC weights +
  shared-expert/FFN folds; `I6` 512-expert `mm_ids_helper_512_10` on gfx1100 (it covers RDNA3_5), BF16-router
  topk-moe fold (RDNA4-only today — a gfx1151 gap too), router+shexp co-launch (RDNA4-only, 512 experts);
  `I7` decode/prefill tuning.  Also check the PLE (`per_layer_token_embd`) host/CPU path and `Q2_0` dense
  coverage when touching the MoE/MMB items.
* **Oracle:** `gate-qsa-multiseq-purity.sh` GQA-12 prefill shapes, `gate-prefill-logits.sh` on the `--sm layer`
  arms, `test-backend-ops -o FLASH_ATTN_QSA/MUL_MAT_ID/MUL_MAT_FUSION`, same-seed greedy text and MTP
  four-axis with a host-expert pin.

## Rules / handoff

* Never apply a `wip/` item to the delivery/fork without the maintainer's explicit instruction; no block,
  renumbering, default flip or `TODO` row without approval.
* Keep each experiment's oracle and numbers here (including refutations); restore `~/llama.cpp` to the release
  tree after a scratch build (this session did).
* When an item is promoted, archive the campaign to `archive/work/` with `RESOLUTION.md` and no stub.
