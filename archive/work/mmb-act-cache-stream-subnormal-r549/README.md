# mmb-act-cache-stream-subnormal-r549

**Status:** FOLDED into block `0006` at r549 (release `v20-c4b6890f8-r549`); no new block.
**Submission:** contributor PR #550 (`@zhq445078388` / `yikuaier <445078388@qq.com>`), base
`v20-8e821c729-r545`; patch `0001-ggml-hip-fix-mmb-q80-act-cache-stream-key-and-subnormal-dinv.patch`
(1 file, `ggml/src/ggml-cuda/mmb.cu`, +292/-124 as submitted; +295/-124 after the fold's
comment correction).
**Archived files:** `0001-ggml-hip-fix-mmb-q80-act-cache-stream-key-and-subnormal-dinv.patch.AS-SUBMITTED`
(sha256 `e12882179ba0898c7ab1b4dfdd9c9ef72a672639d28e1dab6bb982588609eda2`), `PR-BODY.md`,
`SUBMISSION-README.md`.

## What it fixes

1. **Per-stream activation cache isolation** (`g_mmb_fp8_act`, shared by Q8_1-PER32, FP8 and
   I8-FWHT256): keyed by `(ctx, ctx.curr_stream_no)` instead of `(ctx)` only, so a second stream
   cannot read an in-flight conversion from another stream or evict/reuse a live buffer from
   another stream's pool.  Overlapping entries are invalidated across streams on MMB `dst`/`glu`
   writes and buffer/range invalidations; foreign-stream entries are zombie-marked only (never
   `pool_stack_kill`ed from another stream) and reclaimed on their owning stream's next acquire or
   at graph end/teardown.  `mmb_fp8_act_root()` walks only view/no-op wrappers so an in-place
   mutating op cannot alias a pre-mutation root; `mmb_tensor_span_bytes()` computes a saturating
   dim0-stride-aware span; empty map state resets `g_mmb_fp8_act_nonempty`.
2. **Subnormal `amax` guard** in `mmb_q80_quant_act_kernel`: `ok = (amax >= 127.0f * FLT_MIN)`,
   `d_inv = ok ? 127.0f / amax : 0.0f`, `d = ok ? 1.0f / d_inv : 0.0f`, keeping both scales finite
   normal and `roundf(x * d_inv)` in `[-127, 127]` for every IEEE-754 input.  Above the threshold
   the expression is unchanged, so normal-block arithmetic is bit-identical to stock MMQ.

## Assessment and corrections

- **The cache hardening is real and sound, but the PR's reachability claims are overstated.**
  `two-lane-prefill` does not rotate `curr_stream_no` -- both lanes share each backend's in-order
  stream; branch streams exist only under the opt-in `GGML_CUDA_GRAPH_OPT=1` scheduler, and that
  optimizer only builds concurrent events for single-token (`ggml_nrows(node) <= 1`) fork graphs
  while the MMB activation paths require `T >= 128`.  The change is therefore defensive hardening
  (consistent with the other per-stream caches: `q8_1_cache_get` and the BF16 producer cache already
  key on `curr_stream_no`) and moves no default-path arithmetic.  The fold's block-0006 commit note
  and `INVARIANTS.md` r549 record that correction.
- **The subnormal guard removes UB, not an observable NaN in the output.**  In the pre-fix kernel
  `127/amax` overflows to `+Inf` below ~3.73e-37 and `d = 1/d_inv` is 0 (so the block's product
  contribution was already zero); the real defect was the undefined `float -> int8` conversion of
  `Inf`/`NaN`.  Stock `quantize_mmq_q8_1` has no guard at all, so the bit-identical parity holds
  above the threshold, not for subnormal blocks.  The fold corrected the in-code comment to state
  this accurately.
- The submission's `test-backend-ops MUL_MAT` count (3042/3042, including subnormal/outlier cases)
  is on their Windows ROCm 7.2 build; this box reads **3068/3068** with the fold.

## Validation at the fold (tree `7170cd0a79d3955ffe0444494b392e0e38d0dcaa`, gfx1201 ROCm 10.2)

- Coherence: Qwen3.5-4B Q8_0 seed 42 n24 **`7e6229b260f6`** on 1 / 2 / 3 GPUs `-sm tensor`, n20
  **`1c5d32ac537d`** -- unchanged from r548.
- Prefill logits: canonical **0.000017 / 99.922 %**; 3-GPU `-sm tensor` **0.000564 / 98.794 %**
  (unchanged from r548).
- `gate-mmb-i8.sh --skip-kld` **PASS** (14/0/4, default `f89b858b7fbd`, `I8=1` census `gemms=396
  glu_pairs=63 act_cvt=253 act_hit=80`); `gate-mmb-fp8.sh --skip-kld` **PASS** (default
  `97799798a6b1`, `FP8=1` `gemms=1188 glu_pairs=189 act_cvt=759 act_hit=240`).
- `test-backend-ops -b ROCm0 -o MUL_MAT`: **3068/3068 PASS**.
- Cross-arch: `all` builds rc 0 on gfx1100 (`fingon`) and gfx1151 (`halo`), 0 warnings in `mmb.cu`;
  Qwen3.5-9B Q8_0 seed 42 n24 reads **`0fcee4c7c9cb`** on gfx1201, gfx1100 and gfx1151, and default
  == `GGML_CUDA_MMB_Q80_I8=0` on both remote arches.
- `validate-set.sh` PASS (strict 21/21 fresh tarball, tree match, closure 0, syntax 66, credit
  clean, rung 0 unexplained); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK;
  `gate-optional-build.sh` SKIP (0 optional); module coverage 11 arches; GPU faults clean.
- Unrelated pre-existing observation: `gate-graph-opt-streams.sh` fails on the r548 baseline tree
  as well as the folded tree (`GGML_CUDA_GRAPH_OPT=1` segfaults in
  `ggml_cuda_concurrent_event::is_valid()` via `ggml_cuda_graph_evaluate_and_capture`); this change
  does not touch that path and does not fix it.
