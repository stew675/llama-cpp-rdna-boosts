# tests: test-recurrent-state-depth checks against a reference of the verify width, plus the deep sweep (r593)

Split out of #576 as you suggested: this is the test-only part, with no library change, and it stands on its own on
r593. The ngram-v2 / deep-replay feature stays in #576 and sits on top of this.

What changed since the r579 version: rebased onto r593 (which has your r588 head-256 WMMA fix and r591's NemoChonk
rollback changes; no conflict, the patch body is unchanged), and the default of
`LLAMA_TEST_RS_EXACT_BAND` is now `all`. Your gfx1151 run showed why: the default `8,32` left 7 failures there
(`n_rs_seq` 1..7, `rollback=n_rs_seq`), the width 1 to 2 switch that `TODO.md` #491 tracks. A list of switch points
holds only on the arch and model it was measured on, and `all` needs none. A list stays available for anyone who
wants the narrow reference inside one band.

## The bug in the test

On a real quantized model the default gate fails on plain r578 and r579, and the rollback is not at fault. The reference
decodes the accepted prefix in a narrower batch than the verify batch, so it is bit-exact only while the backend
computes both widths with the same kernels:

- 8 columns: quantized weights take MMVQ up to `MMVQ_MAX_BATCH_SIZE` and MMQ above, dense weights MMVF up to
  `MMVF_MAX_BATCH_SIZE` (`mmvq.cuh`, `mmvf.cuh`); the two sides sum in a different order. On Qwen3.8-27B GSQ-RCO
  IQ3_S this alone fails 64 cases, exactly those with a prefix of 8 tokens or fewer behind a verify batch of 9 or more
  (`n_rs_seq` 8..15, 8 rollbacks each). You reproduced the 64.
- 32 columns: the dense BF16 `ssm_alpha`/`ssm_beta` weights take MMVF with F32 activations up to
  `MMVF_MAX_BATCH_SIZE_FLAT` (32) and a BF16 path above (MMB, or BLAS with compute type BF16). Only the deep sweep
  crosses it.

## The fix

A rollback case gets a reference of the verify width: the accepted prefix followed by a different tail of the same
length in one batch, that tail rolled back by the same amount. Every row is causal and the matmuls are per column, so the prefix rows come from the same kernels as in the
rolled-back context and the replay must match bit for bit. A removed token that leaks into the kept state still
shows, because the two removed tails differ. By default every case whose prefix is shorter than the verify batch
takes it. With a list of switch points (`8,32`), only the cases that cross a listed switch take it and the rest keep the
narrow reference, which also checks batch-width parity inside one band.

## Switches (rows for `DIAGNOSTIC.md`, in this PR)

| variable | default | what it does |
|---|---|---|
| `LLAMA_TEST_RS_DEPTHS` | unset: the 1..15 gate | Phase A at these depths (`63`, `16,31,63`, `16-63`), Phase B also at the listed depths above 15, and Phase D at each: a saved and restored sequence state with pending tokens must replay exactly. The ubatch of a case is widened to hold the rollback tail. |
| `LLAMA_TEST_RS_ROLLBACKS` | every rollback | only these (`1,2,62,63`); changes which cases run, never their verdict |
| `LLAMA_TEST_RS_EXACT_BAND` | `all` | every case takes the same-width reference; a list (`8,32`) only the cases across a listed switch; `0` is the old narrow reference (the pre-fix test) |

On the switch points: `8,32` are what Qwen3.8-27B reaches on gfx1201. They are not one constant: `mmvq.cu`'s
`get_mmvq_*_max_batch_*` tables differ per arch and weight type (GCN takes IQ3_S only up to 4 columns, for example),
and your gfx1151 run crosses a switch between widths 1 and 2. That is why the default is now `all`. Your #491 stays
yours to explain on the kernel side; the test no longer depends on it.

## Packaging

- **Base**: `v20-6a72ead81-r593` (fork tip `7ff751287`); first posted on r578, then r579
- **Target fold block**: `0000` (tests)
- **Patch**: `0001-tests-recurrent-state-depth-the-deep-sweep-and-a-ref.patch`, `tests/test-recurrent-state-depth.cpp`
  and one comment line in `tests/CMakeLists.txt`
- `git apply` on `7ff751287` (strict, `--whitespace=error-all`, no `-3`): clean, alone and with #576 and #590 on top;
  the stacked tree equals the tested branch (`2fe3139f6`).
- Your repo checks on the stacked r593 tree: `check-offline-tests` (CPU test build; 2 environment-exempt,
  `test-conversion-fp8` and `test-kv-cache-scales`), `check-gen-docs`, `check-tree-hygiene --diff-from 7ff751287`,
  `check-shlib-symbols` (HIP and CPU builds), `check-credit` and `validate-set`: pass.

## Verification

On r593 (this branch stacked with #576 and #590, `2fe3139f6`, 2026-12-22), Linux, ROCm 10.2, one RX 9070 (gfx1201,
16 GB), Ryzen 9 5900X, default environment. Qwen3.8-27B GSQ-RCO IQ3_S, `-ngl 99 -c 512`:

| run | setting | result | wall |
|---|---|---|---|
| no bands (the default now) | `LLAMA_TEST_RS_EXACT_BAND` unset (`all`) | **PASS**, 0 failures | 2m15s |
| bands | `8,32` | **PASS**, 0 failures | 2m13s |
| the old test | `LLAMA_TEST_RS_EXACT_BAND=0` | FAIL, 64 failures (Phase A, `n_rs_seq` 8..15, as before) | 2m13s |
| deep sweep | `LLAMA_TEST_RS_DEPTHS=63` | **PASS**, 0 failures (Phase A, B and the Phase D restore, state 153.08..367.30 MiB) | 8m07s |

Qwen3.6-35B-A3B Q4_K_M, `-ncmoe 22`, the router's MoE settings with the expert cache off: 96 failures by default
(`all`), 97 with `EXACT_BAND=0`, the same counts as on r589 (the MoE case below). The r593 results equal the
r589 ones line for line, max diffs included.

### Earlier, on r579


Linux, ROCm 10.2, one RX 9070 (gfx1201, 16 GB). Qwen3.8-27B GSQ-RCO IQ3_S, `-ngl 99 -c 512`.

| run | setting | result | wall |
|---|---|---|---|
| bands | `8,32` (the r579 default) | **PASS**, 0 failures | 2m12s |
| the old test | `LLAMA_TEST_RS_EXACT_BAND=0` | FAIL, 64 failures (Phase A, `n_rs_seq` 8..15, as you reproduced) | 2m22s |
| no bands | `LLAMA_TEST_RS_EXACT_BAND=all` | **PASS**, 0 failures | 2m13s |
| deep sweep | `LLAMA_TEST_RS_DEPTHS=63` | **PASS**, 0 failures (126 Phase-A cases, Phase B, Phase D restore, state 366.82..370.69 MiB) | 8m16s |

On qwen35moe the new reference does not clear the gate, and should not be expected to. Qwen3.6-35B-A3B Q4_K_M with
`-ncmoe 22`: 97 failures by default, 96 with `all`, the same cases and values with and without this patch's sweep
(your recorded MoE baseline), on r578 and again on r579. The difference is not the rollback: with experts on the host, changing only the last
token of a fresh, unrolled batch moves the logits of its earlier rows, from 8 or 9 rows up, deterministically and the
same with `-t 1`. On Qwen3.8 on the GPU the same probe gives exactly 0 at every width from 2 to 24, and with `all`
every Phase A case is exactly 0, so the same-width reference masks nothing there. We have not traced the MoE path
further yet.

(Logs: `logs56/rstest-*.log`. Build: this branch on r578, `test-recurrent-state-depth` from the same tree.)

Re-run on r579 (this branch on `f1b11d019`, 2026-12-21): default **PASS** (0 failures, 2m12s), `EXACT_BAND=0` FAIL with
the same 64 failures (2m14s), `all` **PASS** (2m36s), `DEPTHS=63` **PASS** (7m47s). The table above is unchanged by
the rebase.

_Written with Claude Opus 5.5_
