# PR #715 resolution -- RDNA3_0 opt-in Q4_K 16-row strips (r730, 2027-01-01)

**Submission.** Contributor PR #715 (`@briansp2020` / `bsp2020 <bsp2020@gmail.com>`, branch
`wip/q4k-strips-r722`), one commit cut against r722 adding `wip/q4k-strips-r722/` (README, a 1074-line patch,
`LICENSE.citri-museglimmer15`, `test-q4k-strips.cpp`, measure/op/check logs).  Merged into `main`
(`c93ba3a5`) for formal merged-PR acknowledgement; the whole directory moved here (no `wip/` stub).

**Assessment -- accepted; sound opt-in feature, with polish and re-cut onto r729.**  The PR answered
RESOLUTION.md of PR #690: fresh campaign on r722, stock and `Q4KW=1` comparisons on gfx1100, KLD/text/op/width
probe/fault checks, attribution carried in the submission.  The claims check out against the code and reproduce
on r729/gfx1100: a separate opt-in (`GGML_CUDA_Q4K_STRIPS=1`, default OFF) in-memory repack of large
uniform-scale dense Q4_K matrices into 16-row strips, `sudot4` at 1..8 tokens, `v_wmma_i32_16x16x16_iu8` at
9..127, and the exact INT8-Q4_K tile loader from 128 tokens (same bits).  Tested here on r729 `fingon`
(gfx1100, Glimmer 1.5 30B UD-Q4_K_XL, pinned `ROCBLAS_USE_HIPBLASLT=0`):
- repack log `313 of 313 large Q4_K tensors repacked (417 Q4_K tensors in all)`;
- `llama-bench -ub 2048` stock vs strips: pp64 714 -> 785 t/s (+9.9 %), pp512 1145 -> 1200 (+4.8 %),
  pp2048 1233 -> 1279 (+3.8 %), tg128 49.40 -> 49.47 (+0.1 %) (contributor r722 table: +8 / +3 / +3 / +0.8 %);
- KLD vs stock: `--ub 1024` 0.000000 / 100.000 %, `--ub 256` 0.000000 / 100.000 %, `--ub 8` 0.000478 / 98.824 %
  (contributor r722: 0.000427 / 99.585 %);
- `test-q4k-strips` 21/21 on each of five shapes (105/105, exact bits from 128 tokens up);
- `test-logits-width-probe` PASS at P=256 and P=4096; `test-backend-ops -o MUL_MAT` pass;
- repeatable run-to-run text; stock text was identical on the short prose/24-token arms tested here, while the
  contributor reports a difference on their longer server/drafter arms (expected: <128 tokens is not bit-identical);
- gfx1201 and gfx1151 with the env set: `0 of N large Q4_K tensors repacked` and default-identical text (inert).

**Polish and fixes made here.**  (1) Re-cut onto r729 (all files applied cleanly except the
`ggml_backend_cuda_reg_get_proc_address` context, adapted).  (2) Added the CPU backend rejection of the
in-memory type in `ggml-cpu.cpp` and the clamp abort switch case in `ops.cpp` -- without the rejection the CPU
`supports_op` (`src1 F32` short-circuit) claimed a `GGML_TYPE_Q4_K_STRIPS` MUL_MAT and the scheduler could not
place the graph (reproduced abort at `ggml-backend.cpp:2625`).  (3) Routed BF16 src1/dst to the MMB WTYPE-21
tile instead of the F32-only strips kernels (the original `supported` predicate admitted BF16<=128 while
`ggml_cuda_mul_mat_q4k_strips` asserted `dst->type == F32`).  (4) Added a WARN when `GGML_CUDA_Q4KW=1` is also
set (the repacked layout is not Q4_K; Q4KW does nothing for it).  (5) Added the `tests/test-q4k-strips.cpp`
target (self-skips off RDNA3_0), the test oracle 5x21 in gate 99, `ENVIRONMENT.md`/`DIAGNOSTIC.md` §89,
`HIGH-SPEED.md`, numeric row `r730-q4k-strips` (`opt-in`), `third_party/citri-museglimmer15-rx7900xtx/` (MIT
LICENSE unchanged at pinned commit `9d65fd18b15502d0ac9dff7d1488824b51c57243`), NOTICE, CONTRIBUTORS rows, and
gate 99 `scripts/gate-q4k-strips.sh`.

**Placement.**  PR #715 merged into `main` (`c93ba3a5`), submission archived here; folded by
`scripts/fold-into-blocks.py --fix-whitespace` onto r729 (`base` `2836c22f3`, old tip `69f910e9d`):
block `0012` gets the new `q4k-strips.cu`/`.cuh` (explicit owner, keeping closure at 22 -- block `0007` would
have used block `0011`'s `ggml_cuda_convert_lookup`), `ggml.h`, `ops.cpp`, `norm.cu`; `0014` `mmvq.cu` +
`ggml.c`; `0016` `mm.cu` + `mmb.cu`; `0018` `gguf.cpp` + `tests/CMakeLists.txt` + `tests/test-q4k-strips.cpp`
(explicit owner); `0019` `ggml-cpu/ggml-cpu.cpp` + `ggml-cuda.cu` + `src/llama-model.cpp`.  No block
added/renumbered/retired; `0300` unchanged.

**Scope / limits recorded, not claimed fixed.**  Single RDNA3_0 GPU, `K >= 4096`, `>= 16M` weights, only
uniform-scale Q4_K files (Glimmer qualifies 313/313 + drafter 26/26; other files unknown); does not combine
with Q4KW; not validated on RDNA4/gfx1151 beyond inertness (gated off there).  Contributor r722 DFlash-2
writing-pass table (-6..-12 %) is recorded as theirs; not re-timed here.
