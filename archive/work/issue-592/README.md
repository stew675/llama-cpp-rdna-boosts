# wip/issue-592 — Glimmer 1.5 30B + DFlash2: draft/verify slower than upstream (issue #592)

**Status:** CLOSED in r584 (2026-12-21). The residual gap was attributed to the dense pair-fusion matcher bypassing the restored few-row WMMA arm at W=16; fixed and promoted in blocks `0003`/`0007`/`0012` (`release.json` `v20-6a72ead81-r584`). The original handover text follows as the campaign record.

Issue: <https://github.com/stew675/llama-cpp-rdna-boosts/issues/592>
Reporter: @ozrix84 (R9700 / Win11, Muse-Glimmer 1.5 30B UD-Q4_K_XL +
`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, `--spec-type draft-dflash2 --spec-draft-n-max 15`).
Local repro model files: `/llm/models/Glimmer-1.5/30B/Q4_K_XL/` (same three GGUFs);
Lemonade SDK reference binary: `~/lemonade/llama-cli`.

## Close-out (r584, 2026-12-21)

**Resolution.**  All three delivery regressions were fixed and promoted in `v20-6a72ead81-r584`:
`src/llama-graph.{cpp,h}` -> block `0012` (iSWA/hybrid/DSA-iSWA subcache resolution for derived kq-mask reuse),
`ggml/src/ggml-cuda/{mmq-few.cu,quantize.cu,quantize.cuh}` -> block `0007` (upstream RDNA few-row WMMA restored for
the 9..16-column class only; W=1..8 stays MMVQ), and `ggml/src/ggml-cuda/mmq.cu` -> block `0003` (dense pair fusion
declines when either node is claimed by `ggml_cuda_should_use_mmq_few()`, closing the residual W=16 bypass).
Release tree `c66b4121efffc0724ba2bbae68e40d321e570e42`, derived fork tip `e02fdd77c`.

**Verified (gfx1201/ROCm 10.2).**  Glimmer Q4_K_XL width probe P=256 and Qwen3.8-27B Q4_K_M P=512 PASS worst maxdiff
0 (flat+boundary, W=1..8); `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl 484/484; same-seed greedy text identical to base on
Glimmer plain and `draft-dflash2 n_max 15` (`sha256 14b7cfe8...`, 235 chars) and Qwen3.8-27B Q4_K_M (`59ae16a5...`);
canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %; `gate-spec-purity.sh --no-probe --no-four-axis` PASS;
`validate-set.sh` PASS; gfx1100 (`fingon`) and gfx1151 (`halo`) carrier builds rc 0 with width probe PASS,
`MUL_MAT` 484/484 and coherent greedy text.  Target `llama-bench -p 16` 342.8 -> 362.1 t/s (base 368.3);
reporter quick decode 41-52 -> ~68 t/s (base ~68.7).

**Residual / follow-up.**  The target-only gap is ~1-2 % (pp16 362 vs 368; pp16@d4096 335 vs 344), and this dense
model gets little from the delivery's MoE/GDN/QSA/MTP work.  Follow-up optimisation campaign:
[`wip/glimmer-30b-rdna4-opt/`](../../../wip/glimmer-30b-rdna4-opt/README.md).
Records: `WORKLOG.md` 261221.015/.016; `benchmarks/2026-12-21-issue-592-glimmer-dflash2.md`; `INVARIANTS.md` r584;
`patches/README.md` 261221.015.

## Box / build state at handover

- Delivery repo `~/llama-cpp-rdna-boosts/`: this directory is the only new state.
- Working fork `~/llama.cpp`: branch `fix-592`, two commits on top of `a6cfdf590` (r583):
  - `9926eae4f` — derived kq mask reuse across iSWA / hybrid wrappers (`src/llama-graph.cpp/.h`).
  - `853dcf006` — restore RDNA few-row WMMA restricted to the 9..16-column class
    (`ggml/src/ggml-cuda/mmq-few.cu`, `quantize.cu`, `quantize.cuh`).
  - The combined two-commit patch is saved in this directory as
    `fix-592-worktree-2commits.patch` (format-patch of the two commits over `a6cfdf590`).
- `~/llama.cpp/build-rocm`: built from `fix-592` @ `853dcf006` (llama-cli, llama-server,
  llama-bench, test-backend-ops).
- `~/llama.cpp/build-base`: built for comparison from base `6a72ead81` (upstream, no delivery patches).
  Configured with `GGML_CUDA_FA_QUANTS='q4_0-q4_0;q8_0-q8_0;bf16-bf16;f16-f16'` and no
  `GGML_HIP_OFFLOAD_COMPRESS` (base tree has no such option); its binaries are the base snapshot,
  but rebuilding it requires checking out `6a72ead81` again.
- Logs and helper scripts used are copied under `logs/` and `scripts/`.

## Reproduction (1 GPU, gfx1201, ROCm 10.2)

`scripts/quick592n.sh` runs the exact model + drafter, 128 tokens, `-c 8192`, q8_0 K/V, FA on,
n_max 15, seed 42, temp 1.0, with `-lv 4` to read `graphs reused`, draft `dur` and eval time.
The baseline was `build-base/bin/llama-cli` (upstream `6a72ead81`); `build-rocm` is r583 + fixes.

### Finding 1 — graph reuse was broken on iSWA models by the derived kq mask input

At r580/r583, `llm_graph_input_kq_derived::can_reuse()` resolved the graph's memory context only
through `llama_kv_cache_context` and `llama_memory_hybrid_context`; iSWA base/SWA wrappers
(`llama_kv_cache_iswa_context`, `llama_memory_hybrid_iswa_context`, `llama_kv_cache_dsa_iswa_context`)
always returned false. Glimmer's target and DFlash draft both use iSWA, so every verify/draft step
rebuilt the graph: `graphs reused = 1` on r583 (as the reporter saw on r580), versus 8 on the short
arm and ~150 on the 512-token arm after the fix. This alone did not explain the whole delta on this
box (it was worth ~0.9 ms/cycle here), but it is a real delivery defect and the reporter's
`graphs reused = 1` / `1,801` signal.

Fix (`9926eae4f`): record which sub-cache (MAIN/BASE/SWA) a derived input was built on and resolve it
from `params.mctx` through hybrid, iSWA, hybrid-iSWA and DSA-iSWA wrappers on reuse. Verified:
`graphs reused = 8/8` short, `150/160` long, graph reallocs 0, same greedy text as
`LLAMA_KQ_MASK_DERIVED=0`.

### Finding 2 — the 9..16-column dense matmul path lost upstream few-row WMMA in r531

The delivery removed upstream's RDNA few-row WMMA kernel (`mmq-few.cu` + quantize WMMA layout) at
r531 because its 3..16-column window was a width-dependent kernel family inside the 1..8 purity band.
On this model, verify width = n_max + 1 = 16 and the draft noise block = 16; all dominant weights are
Q4_K with K >= 2048 (output.weight 202048x6656 Q4_K included), which upstream few-row WMMA serves
much faster than the delivery's MMQ/MMVQ fallback.

Op-level `test-backend-ops perf -o MUL_MAT -p 'type_a=q4_K'` (gfx1201, 1 GPU, us/run):
`m=4096,n=9,k=14336` base 95.0 -> r583 141.8 (1.49x slower);
`m=4096,n=16,k=14336` base 97.8 -> r583 145.3 (1.49x slower).
The delivery's dense MMVQ band for non-128-row weights also contributed on the shared `output.weight`
(202048 rows) at W=16; disabling it improved r583 by ~14% before WMMA was restored.

Fix (`853dcf006`): restore the upstream RDNA few-row WMMA device code, launchers and quantize layout
from base `6a72ead81`, but **restrict selection to ncols 9..16** (`min_ncols = max(9, range.x)`).
The 1..8 decode/verify band stays on the delivery's single MMVQ family, preserving
`GREEDY-PURITY.md` invariant 1 (W=1..8 must take one family). Op level after the fix:
`m=4096,n=16,k=14336` is 83.95 us (faster than base's 97.8 us).

### Current measured state (3 interleaved rounds, gfx1201, 1 GPU, `quick592n.sh`, n=128)

| arm | decode t/s | draft ms/call (dur/calls) | target verify ms/cycle |
|---|---:|---:|---:|
| base upstream `6a72ead81` | 68.4 / 68.5 / 68.5 | 8.60 / 8.51 / 8.54 (272-275 ms / 32) | 49.4 / 49.4 / 49.4 |
| r583 + both fixes (`853dcf006`) | 62.5 / 62.2 / 62.2 | 10.12 / 10.10 / 10.11 (303-304 ms / 30) | 57.7 / 57.9 / 57.9 |

So the fixes recover most of the reporter's regression (upstream/lemon was ~68-69 t/s in this arm;
pre-fix r583 was ~41-52 t/s depending on run/prompt), but a **residual ~9% decode / ~17% verify
gap remains** on this exact model + drafter.

### Finding 3 (unresolved) — residual ~7-10% dense/verify gap even after WMMA restore

- `llama-bench -p 16 -n 0 -r 20` on the target only: base 366-368 t/s, fixed tip 337-342 t/s
  (~7-8% slower; was ~310 before WMMA restore). `test-backend-ops` Q4_K n=16 now beats base, so the
  residual is not the few-row WMMA matmul path itself.
- Environment toggles that did **not** recover the pp16 gap on the fixed tree:
  `GGML_HIP_FA_GQA16_WMMA=0` (new r583 GQA16 prefill path), `LLAMA_KQ_MASK_DERIVED=0`,
  `GGML_HIP_FA_BAND_WMMA=0`, `GGML_CUDA_FA_KV_NATIVE=0`, `GGML_CUDA_DISABLE_MMVQ_DENSE_BAND=1`,
  `GGML_CUDA_GRAPH_MAX_TOKENS=8`, `GGML_CUDA_DISABLE_FUSION=1`, `GGML_CUDA_MMB=0`,
  `GGML_CUDA_MMVF=0`, `GGML_CUDA_MMQ=0`, `GGML_CUDA_GRID_STALL_PAD=0`,
  `LLAMA_ATTN_ROT_DISABLE=1`, norm-q8/row/rope/fwht fusions off, `GGML_CUDA_DISABLE_VERIFY_GRAPHS=1`.
- `test-backend-ops perf -o FLASH_ATTN_EXT` with the broad `hsk=128,hsv=128` filter timed out
  (exit 124) at handover; run with a narrower model-shape filter or compare FA dispatch/probe
  next. Suspects: delivery FA/tile/band/norm/rope changes on the 52-layer iSWA target and 5-layer
  iSWA draft, not the Q4_K MatMul (which matches/surpasses base).
- The shared `output.weight` is Q4_K with 202048 rows (not a multiple of 128); the delivery's
  `GGML_CUDA_DISABLE_MMVQ_DENSE_BAND` path was a pre-WMMA issue. Check whether any residual shape
  still falls through dense-band MMVQ at W=9..16 where few-row WMMA declines (k<2048 / alignment).

## What remains for the next session

1. **Find/fix the residual W=16 gap** (Finding 3). Compare `test-backend-ops perf -o FLASH_ATTN_EXT`
   at the model shapes with a tight filter, or profile the target verify / draft call; also check
   per-op `RMS_NORM`/`ROPE`/`SET_ROWS` fused vs chain (`GGML_CUDA_DISABLE_FUSION=1` already did not
   move pp16, so inspect the actual kernel census / graph trace).
2. **Verify purity**: `test-logits-width-probe` (or `scripts/gate-spec-purity.sh`) on a K-quant
   model must PASS W=1..8 (existing band unchanged), and a W=16 verify arm must be coherent;
   `test-backend-ops -o MUL_MAT` over Q4_K/Q5_K/Q6_K/IQ4_NL; `scripts/gate-prefill-logits.sh`.
   The restored WMMA window is W=9..16 only, so it should not disturb the 1..8 band contract, but
   this must be demonstrated.
3. **Docs to update when promoting**:
   - `DIAGNOSTIC.md` §34 currently says the RDNA few-row WMMA arm is REMOVED in r531 (and
     `GGML_CUDA_MMQ_FEW_WMMA` not read). Update to: restored for the 9..16-column class on
     RDNA3/RDNA4, W=1..8 remains MMVQ; the retired env stays unread or add its semantics clearly.
   - `ENVIRONMENT.md` §34 pointer and any `GREEDY-PURITY.md`/`INVARIANTS.md` references to r531
     removal; add a new `INVARIANTS.md` entry (next revision r584) with the two fixes and
     measurements.
   - `patches/README.md` block notes: derived-mask fix belongs to block `0012`; WMMA restore belongs
     to block `0007` (the block that removed it at r531). `WORKLOG.md` new dated entries + roll-over
     rule as applicable.
   - Reporter reply and issue closure only after release (no em dashes in the reply).
4. **Recut into delivery blocks** (not done yet; `~/llama.cpp` branch `fix-592` has commits after the
   last block, so use `scripts/recut-chain.py --temp-owner` for these files):
   - `src/llama-graph.cpp` / `src/llama-graph.h` -> block `0012` (fix commit `9926eae4f`).
   - `ggml/src/ggml-cuda/mmq-few.cu`, `quantize.cu`, `quantize.cuh` -> block `0007`
     (WMMA restore commit `853dcf006`; block 0007 is the r531 remover).
   Then `scripts/make-patches.sh`, `scripts/make-release.sh`, `scripts/validate-set.sh`.
5. **Release r584** (base remains `6a72ead81` unless a rebase is requested): whole-set build at tip,
   `check-shlib-symbols.sh`, coherence gate, targeted prefill-logit (the WMMA restore is a decode/
   verify matmul family change; `GGML_CUDA_MMQ_FEW_WMMA` path at W=9..16 is not bit-identical to
   MMQ, so check text/greedy and KLD per the gate policy), `gate-spec-purity.sh` if available,
   gfx1100 (`ssh fingon`) and gfx1151 (`ssh halo`) builds/validation, `fork-refresh.sh --push`,
   tag/push to `origin` (delivery), container worker trigger and `--verify-only`, issue reply and
   close.
6. Also check whether dense-band default should be left as-is or narrowed: with few-row WMMA restored
   it is mostly bypassed for supported Q4_K/Q6_K shapes with k>=2048, but its comment and previous
   measured win (qwen4exp n=9) should be re-checked once the residual is fixed.

## Files saved here

- `fix-592-worktree-2commits.patch` — both fixes as format-patch over `a6cfdf590`.
- `logs/` — base vs r583 pre-WMMA, post-WMMA quick run, lemon reference, Q4_K tbo logs.
- `scripts/` — `quick592.sh` / `quick592n.sh` / `bench592.sh` / `bench592v.sh` helper arms.
