# graph-opt-branch-streams-r550

**Status:** FOLDED at r550 (blocks `0000` + `0003` + `0007` + `0011` + `0016`, no new block); recorded from the
pre-existing observation in `WORKLOG.md` 261217.017 / 261217.018 (`gate-graph-opt-streams.sh`
failed on r548/r549).
**Tree:** `ecd2845a744a5ed0cde93f2be67d641479052b5c` (derived tip `8bdbfb99d`; 21 default patches,
20 official + temporary `0300`).

## Observed failure (pre-fix, r548 and r549)

`BUILD_DIR=$HOME/llama.cpp/build-rocm ./scripts/gate-graph-opt-streams.sh --no-faults` failed at
step A: `text_unset` exited 0 (`147 chars sha=b065f37593b3`), `text_opt1`
(`GGML_CUDA_GRAPH_OPT=1 --fit off` on Qwen3.5-4B Q8_0) exited 139 / SIGSEGV.  gdb put the fault in
`ggml_cuda_concurrent_event::is_valid()` called from `ggml_cuda_graph_evaluate_and_capture()`; the
`-lv 4` census still printed `fork attn_norm-NN, 3 branches -> branch streams 5..7; copy streams
1..4 are reserved (copy_stream() = 1)`.

## Root causes (three, all in the branch-stream feature)

1. **`is_valid()` indexed `write_ranges[stream - 1]` with branch streams 5..7.**  `write_ranges`
   has `n_streams` (3) entries, so the first stream-5 entry wrote out of bounds and corrupted the
   heap inside `std::sort` (fault instruction was the sort write into the vector storage).  The
   r251 fix (`stream - GGML_CUDA_STREAM_BRANCH_BASE` plus a range assert) was lost when the set was
   re-based at r278; the `write_ranges` loop and its `i == stream - 1` skip test are base-relative
   again in block `0016`.
2. **The fork wait named copy streams, not branch streams.**  `try_launch_concurrent_event()` waited
   on `cuda_ctx->stream(device, i)` for `i = 1..n_streams` (streams 1..3, the reserved copy range)
   while the branch mapping is `GGML_CUDA_STREAM_BRANCH_BASE + i` (5..7).  Branch kernels therefore
   never waited for the fork event recorded on the main stream after `attn_norm`.  The join event
   record already used the base; the fork wait now does too (block `0016`).
3. **Two matmul-pair fusions straddled concurrent branch streams.**  With `GGML_CUDA_GRAPH_OPT=1`,
   `ggml_cuda_mul_mat_row_concat_try_fuse` (and, with it disabled,
   `ggml_cuda_mul_mat_dual_output_try_fuse`) fused the attention V and K projections: both consume
   `attn_norm`, so V on stream 6 claimed K on stream 7.  The fused launch ran on V's stream while
   the skipped K node still belonged to the K branch's stream for the following K norm/cache nodes;
   the branch streams are event-ordered, not stream-ordered, against each other.  The result was
   nondeterministic greedy text (`135`/`137`/`146`/`149`/`158` chars across fresh processes) and a
   different 32-token answer from the option-unset arm.  Both matchers now decline while
   `ctx.stream_context().concurrent_events` is non-empty (the existing cpy-batch / get_rows-batch /
   shared-expert rule), in block `0000`.  The same guard covers the other independent pair fusions
   (gate/beta Q8_0 and BF16 pairs, MMQ matmul pair, GDN epilogue pair, L2-norm view pair, TQ/gate+up/
   RMS_NORM+SCALE pairs and the L2-clip K/V fold) in blocks `0000`/`0003`/`0007`/`0011`/`0016`.  Default
   path (no concurrent events) is unchanged.

## Validation on tree `ecd2845a744a5ed0cde93f2be67d641479052b5c` (gfx1201, ROCm 10.2)

- `scripts/gate-graph-opt-streams.sh` **PASS** (with GPU fault scan): `unset` and `opt=1` both
  `147 chars sha=b065f37593b3`; census `fork attn_norm-31, 3 branches -> branch streams 5..7; copy
  streams 1..4 are reserved (copy_stream() = 1)`; journal and all arm logs clean.
- Coherence (Qwen3.5-4B-Q8_0, seed 42, `--fit off`): default and `GGML_CUDA_GRAPH_OPT=1` both read
  n20 `1c5d32ac537d` and n24 `7e6229b260f6`; opt n32 == unset `147 chars sha=b065f37593b3` (r549
  anchors unchanged).
- `scripts/validate-set.sh` **PASS** (strict 21/21 fresh tarball, tree match, closure 0, syntax 66,
  credit 57 handles / 162 rows / 0 debt, rung reconciliation 0 unexplained).
- Whole-set `~/bin/build-llama-rocm` `all` build rc 0; `scripts/check-shlib-symbols.sh` 16/16;
  `scripts/check-gen-docs.sh` OK; `scripts/check-gpu-faults.sh` clean.
- Evidence ledger recorded for tree `ecd2845a744a5ed0cde93f2be67d641479052b5c`:
  `gate-graph-opt-streams`, `validate-set`, `check-shlib-symbols`, `check-gen-docs`, `build`,
  `coherence`, `gpu-faults`.
