# Implementation plan - Muse-Glimmer 1.5 30B RDNA4 boosts

Scope: turn the r595 profiling findings into delivery changes for
`/llm/models/Glimmer-1.5/30B/GSQ-RCO-IQ3_S/` and
`/llm/models/Glimmer-1.5/30B/Q5_K_XL/` on gfx1201 (RDNA4).  Nothing in this plan changes
`patches/` until the item's gates pass and the maintainer approves promotion.

Baseline build: delivery `main` at r597 (`e1953fa1`), base `6a72ead81`, 20 official + 1 temporary
default blocks; local fork build `~/llama.cpp/build-rocm` (ROCm 10.2).  The preliminary W1 patch
was cut against r595 and is backed up in `preliminary/`; re-cut it onto the current release tree
before promotion.

## Order and dependencies

1. **W1** - Q6_K dense hipBLASLt route floor 1024.  Small, measured, independent.
2. **W2** - dense single-expert exact INT8-WMMA wrapper around the existing routed exact kernels.
   Main GSQ/Q5 prefill campaign; depends on an op-level baseline and can be staged per type.
3. **W4a** - DFlash2 single-op convolution fusion.  Low-priority, small measured ceiling on this
   model; requires maintainer approval for a new `ggml` op if promoted.
4. **W3** - exact pruned LM head for IQ4_XS/Q5_K.  Larger engineering/sampler work, ~2 % decode
   target; after W1/W2.
5. **W5** - optional exact IQ3_S dense shape predicate cleanup; close as "leave as-is" if no
   clean shape rule appears.

Non-goals / already rejected in this campaign: Q5_K/Q6_K dense VDR4 (measured ~+1 % decode,
moves greedy text); generic MMB BF16 dense tile (slower than MMQ on both models); lossy
`GGML_CUDA_MMB_FP8`/`I8` as a default (already documented opt-in, +45 %/+18 % prefill on Q5_K_XL,
flat on GSQ-RCO).

---

## W1 - Q6_K dense RDNA4 hipBLASLt route floor 1536 -> 1024

### Current state

- `ggml/src/ggml-cuda/mmq.cu`, `ggml_cuda_should_use_mmq()`, RDNA4 branch:
  `GGML_CUDA_CC_IS_RDNA4(cc) && n_experts == 0 && ggml_cuda_rdna4_kquant_cublas() &&
  (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K) && ne11 >= 1536` returns `false`, routing
  the dense prefill GEMM to the dequant-BF16 + hipBLASLt path.
- The predicate `ggml_cuda_rdna4_kquant_cublas()` is in `ggml/src/ggml-cuda/mmq.cu`; the
  BF16 compute-type choice in `ggml/src/ggml-cuda/mm.cu` reads the same predicate (r483).
- Existing kill switches: `GGML_CUDA_RDNA4_CUBLAS_KQUANT=0` and `ROCBLAS_USE_HIPBLASLT=0`.
- Existing r483 record notes the shared-floor crossover probe; this item proposes a **per-type**
  floor: Q6_K breaks even at 1024, Q4_K does not.

### Implementation steps

1. Apply/refresh `preliminary/0001-q6k-dense-cublas-route-min-t-1024.patch` on the current
   release tree.  Change the condition to:
   ```cpp
   const int64_t rdna4_kquant_min_t = type == GGML_TYPE_Q6_K ? 1024 : 1536;
   if (GGML_CUDA_CC_IS_RDNA4(cc) && n_experts == 0 && ggml_cuda_rdna4_kquant_cublas() &&
           (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K) && ne11 >= rdna4_kquant_min_t) {
       return false;
   }
   ```
   Keep the measurements comment in the source concise (r597 style: measured Q6_K inputs, Q4_K
   regression control, r483 route reference).  Do not add a new env var: existing
   `GGML_CUDA_RDNA4_CUBLAS_KQUANT=0` / `ROCBLAS_USE_HIPBLASLT=0` remain the A/B and kill switches.
2. Measure the new floor at `-ub 1024` on the two target files plus the Q4_K control:
   - `Q5_K_XL`: `llama-bench -m ... -p 1024 -n 0 -r 3 -fa on -ctk q8_0 -ctv q8_0 -ub 1024`
     (measured base 1370-1380 -> route 1486-1513 t/s).
   - `Qwen3.8-27B Q6_K`: measured base 1246.8 -> route 1322.2/1318.6 t/s.
   - `Qwen3.8-27B UD-Q4_K_XL` control: measured base 1547.8 -> 1503.0 t/s; floor stays 1536.
   - `GSQ-RCO-IQ3_S` control: no Q6_K/Q4_K body; should be unchanged.
3. Check text and route reachability on a prompt longer than one ubatch:
   - 1446-token prompt, `--temp 0 --seed 42 -n 24`, `-ub 1024`: greedy text identical
     route-on vs route-off (recorded from the assessment).
   - Note the first-use hipBLASLt cost (~0.2 s in one-shot `llama-cli`): report both the warmed
     `llama-bench` result and the one-shot CLI observation so the record is honest about where the
     win lands (long-lived/server runs vs a single-prompt CLI run).
4. Gates before promotion:
   - `scripts/validate-set.sh` after re-cut.
   - `scripts/gate-prefill-logits.sh --family-switch` / `--ab "GGML_CUDA_RDNA4_CUBLAS_KQUANT=0"`
     at a point that reaches the Q6_K route at `ub 1024`, plus the existing `ub 2048` point.  The
     r483 route record is 0.000486 / 99.02 % top-p vs MMQ at ctx 2048 -ub 2048; record the
     equivalent ub 1024 measurement for Q6_K.
   - `test-logits-width-probe` with the route engaged (`RS=0` worst maxdiff 0 at P=1024/4096 as
     in r483); `test-backend-ops test -o MUL_MAT -p 'type_a=(q4_K|q6_K)'`; same-seed greedy text
     on Q5_K_XL, Qwen3.8 Q6_K and Q4_K_XL; `-ub 512` and `-ub 2048` arms unchanged (Q4_K floor
     1536; Q6_K floor 1024 only reaches `ne11 == 1024` and the 1024..1535 band).
   - Remote/portability: RDNA4-only route; build gfx1100/gfx1151 checks are compile/neutrality
     only (no code path change there), plus Windows path check if a comment edits shared lines.
5. Promotion target: `ggml/src/ggml-cuda/mmq.cu` route lines live in block `0003` (the
   quantize-dispatch layer per `patches/0003-...`); confirm the last-toucher at re-cut.  No new
   block, no renumbering.

### Exit criteria

- +6 % or better on Qwen3.8-27B Q6_K `pp1024 ub1024`, +7 % or better on Q5_K_XL
  `pp1024 ub1024`, Q4_K control not regressed.
- Prefill-logit gate within delivery limits (same class as existing r483 route), greedy text
  identical on all checked models, width probe and MUL_MAT green, `validate-set.sh` PASS.
- If the ub 1024 prefill-logit result is outside limits, stop and leave the floor at 1536.

---

## W2 - Dense single-expert exact INT8-WMMA prefill for IQ/Q_K types

### Problem

GSQ-RCO-IQ3_S prefill is ~85 % MMQ on IQ3_XXS (21.0 %), Q3_K (15.8 %), IQ3_S (8.2 % in addition
to the exact path), Q2_K (8.0 %), IQ2_S (5.6 %), IQ2_XS (2.9 %), IQ2_XXS (2.2 %), IQ4_XS (1.9 %).
Q5_K_XL prefill is 43.4 % Q6_K + 38.3 % Q5_K MMQ.  Existing dense MMB BF16 is slower, and
existing dense exact paths cover only Q8_0/Q5_0/IQ4_NL/IQ3_S (and IQ3_S is net neutral on GSQ).

The delivery already ships exact, MMQ-bit-identical INT8-WMMA kernels in
`ggml/src/ggml-cuda/mmq-moe-kq-f16.cu`:

- `mkqk_*` for Q4_K / Q5_K / Q6_K (`QT=0/1/2`; exact DS4/D4 activation quantizer, same integer
  codes and accumulation order as MMQ; comment block at line 3760).
- `mkqi_*` for IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS / IQ4_NL / Q2_0 (`QT=3/4/5/6/7/8`; exact 32-value
  Q8_1 D4 activation quantizer and grid/table codes; comment block at line 2537).

They currently run only for `MUL_MAT_ID` (`ggml_cuda_moe_kq_f16_mul_mat_id()` from the
`ggml_cuda_mul_mat_q` id path).  Dense `MUL_MAT` never calls them.

### Approach

Start with a **dense single-expert wrapper** that reuses the exact kernel bodies and their
dequant/load helpers rather than writing new arithmetic.  Two implementation options:

- **Option A (lowest risk to arithmetic):** add a dense entry point in `mmq-moe-kq-f16.cu` that
  calls the existing `mkqk_kernel` / `mkqi_kernel` with a synthetic single expert:
  - weight tensor viewed as `ne[2] == 1` (one expert), `n_expert_used == 1`;
  - activation viewed as `per_token` (`ne11 == 1`, `ne12 == T`) so `yq` rows are tokens 0..T-1;
  - `ids_dst` identity 0..T-1 (or `nullptr` fast path in the kernel's `ids_sh` load and output
    store so no identity buffer is allocated per matmul);
  - `expert_bounds = [0, T]` and descriptors `jt << 16` for `jt = 0..ceil(T/J)-1`.
  Avoid per-matmul metadata launches: either add `ids_dst == nullptr` / `expert_bounds == nullptr`
  handling in the kernels (dense flag template) or cache one small metadata buffer keyed by T.
- **Option B (cleaner dense kernel):** template the existing `mkqk_kernel` / `mkqi_kernel` on
  `bool DENSE` (or factor the shared inner K loop) so the dense path skips descriptor-bounds
  indirection, directly indexes token rows and writes dense `[T, M]`, and keeps the same exact
  integer arithmetic.  Higher edit surface, but avoids routed-kernel overhead and lets the dense
  tile geometry be tuned separately.

Begin with Option A behind a diagnostic env switch (default **off** during development) to get an
op-level timing signal quickly; move to Option B only if the routed kernel's J=32/64 geometry
cannot serve dense shapes well.

### Integration point and predicates

- Dense dispatch: `ggml/src/ggml-cuda/mmq.cu` `ggml_cuda_mul_mat_q()` / the
  `ggml_cuda_should_use_mmq` dense path (before `ggml_cuda_mul_mat_q_switch_type`), or a helper in
  `mmq-moe-kq-f16.cu` called from `ggml_cuda_mul_mat_q` for `ids == nullptr`.
- Required shape checks (mirror routed conditions): RDNA4, F32 src1/dst, contiguous src0/src1/dst,
  model weight buffer (not compute), alignment per `mkqf_walign`/`mkqf_weight_aligned`,
  `K % 256 == 0` for k-quants/IQ256 (or 128 for IQ128 types via `mkqf_type_uses_128`), M/T
  bounds, T floor (`>= 128` or the eventual tuned crossover; keep decode/verify band untouched),
  `n_experts == 0`, no unsupported fusion flags (start with standalone MUL_MAT; add GLU fusion
  only after standalone is measured).
- Do not route Q8_0 through this (existing exact Q8_0 dense path is separate); group types by
  kernel family per matmul (mkqk requires all k-quant types same family; mkqi requires all IQ
  types; mixed types fall back to MMQ).
- Kill switch: add `GGML_CUDA_DENSE_KQ_I8=0` (and/or `GGML_CUDA_DENSE_IQ_I8=0` if split) as a
  diagnostic env var in the implementation; document in `DIAGNOSTIC.md` (and `ENVIRONMENT.md`
  pointer per policy) only at promotion.  Default-on only after every gate passes (default-on
  policy).

### Implementation steps

1. **Op-level baseline first.**  Add/shape `test-backend-ops perf` runs at the actual Glimmer
   shapes (M=6656/19968, K=6656/19968 and M=4096/K=6656; N/T = 1, 8, 16, 128, 512, 1024) for
   Q5_K, Q6_K, Q4_K, IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS.  Record default MMQ, `MMB_FP8=1` (where
   supported), and the existing dense exact path.  This is the oracle for whether the routed
   kernel geometry transfers to dense.
2. **Prototype mkqk dense for Q5_K/Q6_K (and Q4_K) behind the switch.**  First test the routed
   `mkqk_kernel` shape as-is (J=32/64) on dense M/T shapes.  Measure kernel time and count
   weight-read passes:
   - If J=64 is within ~5 % of MMQ at T=512/1024, keep and tune.
   - If weight-read amplification makes it lose, add a dense J=128 variant (shared memory sizing:
     `ytile[J][KS]` with J=128 and `ystile[8][J]`; verify LDS budget/VGPR/spill) or use the
     existing 128x128 exact tile geometry.  Do not change arithmetic when changing tile geometry.
3. **Verify exactness before speed claim.**  Compare dense mkqk output against MMQ for Q5_K/Q6_K:
   `LLAMA_TEST_OP_NMSE=1` / test-backend-ops MUL_MAT, same-seed greedy text
   (target Q5_K_XL and a dense Q6_K model), and `gate-prefill-logits.sh --ab
   "GGML_CUDA_DENSE_KQ_I8=0"` on a point that reaches the path.  Target: bit-identical or within
   the existing exact-path class (routed mkqk is documented bit-identical to MMQ's exact chain).
4. **Extend to mkqi dense for GSQ-RCO types.**  Wire `IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS/IQ4_NL/Q2_0`
   through `mkqi_kernel`; note `mkqf_type_uses_128` (IQ4_NL/IQ4_XS are 128-value blocks; IQ2_S/
   IQ3_XXS/IQ3_S/Q2_0 are 256) and `mkqi_iq256_scale_f32`/`mkqi_iq128_scale_f32` selectors.
   Test the two dominant GSQ types (IQ3_XXS, IQ3_S) first, then IQ2_S/IQ4_XS.
5. **Add fused dense GLU only after standalone wins.**  Q5_K_XL/Q5/Q6 and GSQ's 11
   gate+up-matching layers use `GLU(SwiGLU)` over two same-type MUL_MATs.  The routed code has
   `mkqk_glu_kernel`/`mkqi_iq256_glu_kernel`; adding dense fused GLU is a separate step with its
   own `test-backend-ops -o MUL_MAT_FUSION` cases and census.  Do not gate the standalone work on
   the fused lane.
6. **Fallback coverage note.**  `Q3_K` (15.8 % GSQ), `Q2_K` (8.0 %), `IQ2_XS` (2.9 %),
   `IQ2_XXS` (2.2 %) and `IQ1_*` are not in mkqi/mkqk.  Measure the gain from the covered types
   first; only extend to these types (new exact unpack helpers in the same harness) if the
   covered-type win is real and the remaining 20-25 % justifies it.
7. **Productionize.**  Default-on on RDNA4 with the diagnostic kill switch and a `-lv 4` census
   (the routed kernels already have a census/family pattern; add dense counters).  Make sure
   non-RDNA4 builds compile and remain inert (`#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)`
   around the kernels, host predicate returns false elsewhere).  Apply `check-windows-paths.sh`
   and `check-shlib-symbols.sh` if any new header/entry point is added.

### Files / block ownership

- `ggml/src/ggml-cuda/mmq-moe-kq-f16.cu` / `.cuh`: dense wrapper, optional `DENSE` template,
  identity/dense metadata handling, dense kernel launch.
- `ggml/src/ggml-cuda/mmq.cu`: call site / predicate in dense dispatch.
- `tests/test-backend-ops.cpp`: dense MUL_MAT cases if new shapes/params are added (use the
  existing MUL_MAT harness, not a new test binary).
- Block: `0006` is the MoE/MMB quantized layer that owns `mmq-moe-kq-f16.cu`; `0012` carries any
  graph/loader glue per line ownership.  Confirm last-toucher via `scripts/recut-chain.py` or the
  block diff before cutting; no new block unless the maintainer decides otherwise.

### Gates / exit criteria

- Op-level: dense exact kernel beats MMQ by a clear margin on at least one target shape/type
  (record T=512 and T=1024 separately); no regression on decode/verify band (T<=16 untouched).
- End-to-end: GSQ-RCO prefill improvement on `pp512/pp1024` if mkqi wins; Q5_K_XL prefill
  improvement on `pp1024` if mkqk wins (compare also against W1 route and existing FP8 opt-in).
- Correctness: same-seed greedy text identical for all arms, `gate-prefill-logits.sh` with the
  dense switch off (default-on must be at least as exact as the current MMQ path; report KLD
  against current release), `test-backend-ops test -o MUL_MAT` and `MUL_MAT_FUSION` green,
  width probe W=1..8 unchanged, `validate-set.sh` PASS, gfx1100/gfx1151 compile+neutrality.
- If the routed kernel geometry does not beat MMQ on dense shapes, record the negative result
  here and stop before touching `patches/`.

---

## W3 - Exact pruned LM head for IQ4_XS / Q5_K (decode)

### Current state

- GSQ output head: IQ4_XS, 202048 x 6656 (~4.8 % of `tg128` time, ~1.1 ms/token).
- Q5_K_XL output head: Q5_K, 202048 x 6656 (~4.0 % of `tg128` time, ~1.5 ms/token).
- Decode is at ~90 % of DRAM bandwidth; the head is a full-vocabulary GEMV per token.  In a
  backend-sampled greedy/top-k chain, only the top-k rows' exact logits are needed, but any
  pruning must be **exact**: same selected rows, same logits/values, same tie behaviour.

### Design work

1. Identify the backend sampling integration points: graph product metadata for the output
   projection (`build_sampling`/`llama-sampler.cpp`), and the mmvq dispatch for the head
   (`ggml_cuda_mul_mat` / MMVQ `MUL_MAT` path).  Gate the arm on: RDNA4, `MUL_MAT` with model
   output tensor, backend-sampled chain whose rank-relevant first sampler is greedy or top-k with
   `k <= K_max` (start with `K_max = 16` or 20), prompt batch excluded (`T == 1`), no unsupported
   fusion, no MTP/draft readback.
2. For each target weight format, define an exact bound and staged read:
   - **Q5_K**: `block_q5_K` has `dm` (d/dmin), `scales` (6-bit), `qh` (1-bit high plane), `qs`
     (4-bit low plane).  Reading `qh` plus header/scale fields (and the activation quantized
     q8_1 per-32 scale/sum) gives a cheap row bound; only candidate rows read `qs` / exact dot.
     Alternatively split each row's bytes into a coarse high-bit plane and exact refinement
     pass; verify bound soundness in a unit test against scalar dequant.
   - **IQ4_XS**: `block_iq4_xs` has `d`, 6-bit sub-block scales, 4-bit nibbles via the IQ4_NL
     table.  A bound from sub-block max magnitude times activation norm/scale can prune rows
     before exact decode; account for negative nibbles/table range exactly.
3. Implementation shape: a new module (e.g. `ggml/src/ggml-cuda/head-prune.cuh/.cu`, or a
   dedicated helper called from `mmvq.cu`) that only runs on the head matrix and returns exact
   logits or `-inf` for pruned rows; full fallback for any unmarked product or `T > 1`; never
   rewrite weights in place unless a reversible readback path and validation exist (prefer a
   read-only bound pass first; weight rewrite is a second step only if traffic proves it needed).
4. Tests:
   - synthetic exactness check: random IQ4_XS/Q5_K rows and activations, greedy/top-k 1..20,
     every selected row/value identical to full head (including ties, zero rows, subnormals);
   - model arms on GSQ-RCO and Q5_K_XL: greedy and top-k at temp 0/1, prompt batches unchanged,
     DFlash2 draft acceptance unchanged (target head path only), MTP if tested;
   - kill switch `GGML_CUDA_HEAD_PRUNE=0` (diagnostic) and no-op when no backend sampling.
5. Gates: same-seed greedy text, `gate-prefill-logits.sh` (prefill must be untouched/inert),
   `gate-spec-*` / DFlash arms where draft reads the target head, `test-backend-ops` and
   `validate-set.sh` if promoted.  New env var documentation in DIAGNOSTIC.md/ENVIRONMENT.md.
   Exit only if measured end-to-end `tg128` gain is worthwhile (target ~1.5-2 %).

---

## W4 - DFlash2 draft-path fusions

Measured on GSQ-Draft (`llama-cli`, n=64, short prompt): total kernel time ~1.34 s, draft GPU
work ~7-9 %; DFlash2 convolution graph elementwise kernels ~0.011 s over 19 draft calls (~0.8 %
of eval).  DFlash2 is a 5-layer dense drafter with `d_conv kernel=2`, `group_size=16`,
`block_size=16`; the upstream graph builds each conv as ~9 elementwise/cont/pad/mul/add nodes.

### W4a - Single-op DFlash2 convolution (low priority, ~1 % ceiling)

1. Add one `ggml` op for the dynamic grouped convolution side (`ggml_dflash_conv` or a narrow
   helper) with op params `side` and `block_size`, taking `hidden`, `dynamic`, `base`; define
   exact semantics matching `build_dflash2_conv` node order (weight add, per-tap mul, add order
   with no FMA contraction on HIP; left padding for taps past block start).
2. CPU reference implementation in `ggml/src/ggml-cpu/ops.cpp` and CUDA kernel
   `ggml/src/ggml-cuda/dflash-conv.cu` + dispatch in `ggml-cuda.cu` (`compute_forward`,
   `supports_op`).  Equality checked with a `test-backend-ops` `DFLASH_CONV` case against the
   separate-node chain (error 0, not tolerance) on random shapes matching Glimmer (n_embd 6656,
   groups 416, kernel 2, block 16, tokens multiples).
3. Replace the node chain in `src/models/dflash.cpp` / `src/models/dflash2.cpp`
   `build_dflash2_conv()` behind a kill switch (e.g. `LLAMA_DFLASH_CONV_OP=0`), preserving the
   old chain for A/B.  Note: this adds an enum/API in `ggml.h`; check `check-hub-header-churn.py`
   (code change allowed, but keep declaration narrow if possible), and get maintainer approval
   before promotion because it is a new op (even though no new block is needed; fold into block
   `0013` with graph/model files in `0012` as line ownership dictates).
4. Measure: kernel count and wall time on GSQ-Draft and Q5-Draft, greedy text/draft acceptance
   identical; expected ~1 % eval at best.  Proceed only if kernel-count/launch saving is worth
   the new op surface.

### W4b - Drafter GEMM+epilogue fusion / device-resident target features (deferred)

1. Profile drafter per-kernel time on GSQ-Draft at `n_max=15`: classify draft matmuls
   (`mul_mat_q_few_wmma` Q4_K ~5.7 % eval, selector/head, conv) and host/device copies.
2. Candidate A: fuse q/k/v matmuls with their norm+rope epilogues, and conv projection matmuls
   with conv prepare/quantize, on the existing few-row WMMA path (equivalent arithmetic to the
   chain, validated op-by-op).  Candidate B: keep the target's extracted layer inputs on device
   for the draft's read-in-place path to remove the host round trip; measured copies are tiny on
   GSQ, so only pursue if the Q5-K_XL / DFlash2 long-context shape shows copy cost.
3. No code until per-kernel profile shows >=3 % eval headroom after W4a; report ceiling first.

---

## W5 - Optional exact IQ3_S dense predicate cleanup

Finding: exact IQ3_S dense path is ~neutral/slightly negative on GSQ-RCO (`pp1024 ub1024`
1505 vs 1513 t/s `MMB=0`; op-level M=4096,N=512,K=14336 83.4 vs 89.3 TFLOPS), while it was a
measured win on Qwen3.8-27B IQ3_S when introduced (r533/r583 records).  Do not globally disable
it.  If W1/W2 leave time:

1. Sweep op-level `test-backend-ops perf -o MUL_MAT` exact-on vs exact-off on the actual
   GSQ-RCO shapes (M 4096/6656/19968, K 4096/6656/19968, N 512/1024) and the Qwen3.8 shapes
   (M 17408/K 5120, M 10240/K 5120, M 5120/K 17408, N 512).
2. Look for a clean predicate (M/K range or tile geometry) where exact loses; do not add a
   model-specific check.  If no clean rule exists, record the measurement and close W5 as
   "leave as-is".

---

## Verification commands and box hygiene (all work items)

All arms serial, never parallel; pin `HIP_VISIBLE_DEVICES=0`; `llama-cli` always
`--single-turn --no-display-prompt` for scripted output; no `-lv` on text-hash arms, `-lv 4` only
on census arms.

```bash
# W1 prefill A/B (base vs candidate library/build)
HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/llama-bench \
  -m /llm/models/Glimmer-1.5/30B/Q5_K_XL/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf \
  -p 1024 -n 0 -r 3 -fa on -ctk q8_0 -ctv q8_0 -ub 1024

HIP_VISIBLE_DEVICES=0 env GGML_CUDA_RDNA4_CUBLAS_KQUANT=0 ./build-rocm/bin/llama-bench \
  -m /llm/models/Glimmer-1.5/30B/Q5_K_XL/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf \
  -p 1024 -n 0 -r 3 -fa on -ctk q8_0 -ctv q8_0 -ub 1024

# GSQ-RCO baseline/profiling
HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/llama-bench \
  -m /llm/models/Glimmer-1.5/30B/GSQ-RCO-IQ3_S/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  -p 512,1024 -n 0 -r 2 -fa on -ctk q8_0 -ctv q8_0 -ub 512

# op-level oracle
HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/test-backend-ops perf -o MUL_MAT \
  -p 'type_a=(q5_K|q6_K|iq3_xxs|iq3_s|iq2_s)' 
HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/test-backend-ops test -o MUL_MAT \
  -p 'type_a=(q4_K|q5_K|q6_K|iq3_xxs|iq3_s|iq2_s|iq4_xs)'

# greedy text identity (short prompt) and long-prompt route reachability
HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/llama-cli -m MODEL -ngl 999 \
  -c 4096 -b 1024 -ub 1024 -fa on -ctk q8_0 -ctv q8_0 -np 1 -t 8 \
  --temp 0 --seed 42 -p "The capital of France is" -n 32 \
  --no-display-prompt --single-turn
```

Before promotion of any item: report findings first; re-cut via the delivery scripts, run
`scripts/validate-set.sh`, `scripts/gate-prefill-logits.sh` (as applicable), and the item's
specific gates; record the dated entry in `WORKLOG.md`, the layer note in `patches/README.md`,
and the invariant/fact in `INVARIANTS.md` only after the maintainer approves promotion.
