# PR #688 resolution -- Q8_1 arena grow-and-copy waits for its writers and for the copy (r700, 2026-12-30)

**Outcome:** accepted and integrated into existing block `0014` by last-touch ownership.  No block added,
renumbered or retired; no CLI option or `#define`; one diagnostic test hook (`GGML_CUDA_Q8_1_ARENA_MIB`,
default 32, documented in `DIAGNOSTIC.md` / `ENVIRONMENT.md` §82) and a gate-82 regression arm were added so
the grow-and-copy path is deterministically reachable.  The PR is merged into `main` for the formal merged-PR
acknowledgement, and the submission directory is archived here whole (no stub).

## What the PR proposed

`q8_1_cache_get()` grows the Q8_1 activation arena with `cudaMemcpy(new_arena, q8_1_arena, q8_1_arena_pos,
cudaMemcpyDeviceToDevice)`.  The copy runs on the null stream while the kernels that wrote the cached entries
run on non-blocking streams, so (a) the copy could read an entry before its producer finished writing it, and
(b) a device-to-device copy may return before it has completed on HIP, so a later launch could read the new
arena too early.  The patch brackets the copy with `cudaDeviceSynchronize()`.

Contributor evidence (7900 XTX, ROCm 10.1, Muse Glimmer 1.5 30B UD-Q4_K_XL, q8_0 KV, P=256): with a debug
arena start size of 1 MiB or 4 MiB, stock fails `test-logits-width-probe` (`width_purity=FAIL`); wait before
alone passes 4 MiB but fails width 8 at 1 MiB, wait after alone fails both, and both waits pass with hashes
equal to the normal 32 MiB run.  At the normal 32 MiB their tree did grow the arena (33 452 544 of 33 554 432
bytes in use) but did no visible damage in their runs.

## Independent assessment (gfx1201, ROCm 10.2, 3x R9700)

The mechanism is real and the fix is sound; the PR needed only comment polish plus a regression instrument
that does not require a debug-only diff.

Reproduced on the r699 tree `cdcbf074a23b512195f097a2cd8611a6aee6c538` with the contributor's
`logs/debug-start-size.diff` (`DBG_ARENA_LOG2` / `DBG_ARENA_SYNC`) and the same Glimmer model/prompt at
P=256, ub=512, q8_0 KV:

| arena min | sync mask | growths | flat maxdiff | boundary maxdiff | result |
|---|---|---|---|---|---|
| 1 MiB | none (stock) | 58 | 6.95402 | 1.08475 | **FAIL** (widths 2, 7 differ) |
| 1 MiB | before only | 58 | 0 | 0 | PASS |
| 1 MiB | after only | 58 | 6.95402 | 1.08475 | **FAIL** |
| 1 MiB | before + after | 58 | 0 | 0 | PASS, hashes == default 32 MiB |
| 4 MiB | none (stock) | 26 | 0.669686 | 1.10063 | **FAIL** (widths 2, 8 at flat; width 8 at boundary) |
| 4 MiB | before + after | 26 | 0 | 0 | PASS, hashes == default 32 MiB |

On this box wait-before alone also passed at 1 MiB and 4 MiB (the after-copy race did not manifest here);
the contributor's 7900 XTX measured it needed both.  The patch keeps both waits: the after-wait is required on
HIP where a device-to-device `cudaMemcpy` may return before completion, and growth is rare (32 MiB minimum,
at least doubling).  At the default 32 MiB our tree read 0 growths at P=256 (the contributor's fork had a
further repack patch using more of the arena), so the deterministic oracle is the lowered minimum, not the
default size.  `cudaDeviceSynchronize` here is not a graph-capture regression: the multi-token graphs that can
grow the arena are not captured, and growth already used a synchronous `cudaMemcpy` outside capture.

## Adaptations made here

1. **Comment** rewritten to name both races (writers before the copy, copy completion before the next launch)
   and the null-stream/non-blocking-stream reason.
2. **`GGML_CUDA_Q8_1_ARENA_MIB`** (default 32; diagnostic test hook, `DIAGNOSTIC.md` §82): lower bound on the
   initial arena size; a lower value makes the grow-and-copy path run many times in a short run.  It changes
   only the minimum, not the doubling rule, and is never needed to run the delivery.
3. **Gate 82 `scripts/gate-q8-1-cache-lifetime.sh`** gained the arena-grow width-purity arm: Glimmer 30B
   UD-Q4_K_XL, P=256, ub=512, q8_0 KV, run at `GGML_CUDA_Q8_1_ARENA_MIB=1` and at the default 32 MiB; both
   probe arms must read `width_purity=PASS` and the arena-1 MiB row hashes must equal the default arm.  The
   pre-fix build fails the `1` arm with `width_purity=FAIL`; fixed PASS with identical hashes.

## Integration

Merged PR #688 into `main` (`13974c28`, formal merged-PR acknowledgement), moved `wip/q8-arena-copy-r692/`
whole to this directory, and folded `ggml/src/ggml-cuda/common-context.cuh` with
`scripts/fold-into-blocks.py --fix-whitespace` by last-touch into block `0014` on the official r699 chain
(`base` `96585a55b`, old official tip `025227b3d`, new official tree
`e7a46a9af7ddac250768c27782fdfbcc2da7cc25`), then replayed temporary `0300` unchanged on top to reach tree
`f2f159bce894043d547a86c224d77160bc9eef59` (derived tip `d3d092784`).  No block added/renumbered/retired;
patches regenerated with `make-patches.sh`; `release.json` derived as `v20-96585a55b-r700` (20 official +
`0300` = 21 default, 0 optional).

## Validation on tree `f2f159bce894043d547a86c224d77160bc9eef59` (derived tip `d3d092784`)

- `scripts/validate-set.sh` **PASS** -- strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17
  within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 1 new env, hub churn
  code-only (`common-context.cuh`), credit 67 handles / 269 rows / 0 debt, numeric register 97 rows.
- `check-credit.sh --strict` PASS; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16;
  `check-offline-tests.sh` PASS (4 environment-exempt); `gate-optional-build.sh` SKIP (0 optional).
- Whole-set clean `~/bin/build-llama-rocm` (`CLEAN=1`) rc 0 at the tree.
- `gate-q8-1-cache-lifetime.sh` (gate 82) **PASS** with the new arena-grow arm: PPL 3.7950 on local Qwen4
  GSQ-RCO-Q4_K_S, two fresh CLI hashes `0c07985c4e22`, `MUL_MAT_OFFSET_VIEWS` 24/24, arena-grow width probe
  default and 1 MiB PASS with identical row hashes, GPU journal clean.
- `gate-rdna-verify-step.sh` (gate 85) **PASS**: census/op matrix/derived reuse/width probe/DFlash
  `9c7d38614880`/mixed-layout Q8_1 cache key, journal clean.
- Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (Qwen3.8-27B Q8_0, 40 chunks, Qwen3.8 base).
- Coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU layer and 3-GPU tensor).
- MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp
  n3 vs none): `none == draft-mtp` all axes (R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666
  cc067c8ccfd9`, K `2167 5ebd156073f6`).
- `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` (Qwen3.8-27B Q8_0, 3-GPU tensor, q8_0 KV) rc 0.
- `check-gpu-faults.sh --since "2026-12-30 09:15:00"` clean.
- Cross-arch gfx1100 (`fingon`) and gfx1151 (`halo`) builds/coherence were not run (hosts unavailable); the
  change is architecture-neutral host-side stream ordering around an existing `cudaMemcpy` plus a diagnostic
  minimum size.

## Records

`patches/README.md` 261230.008; `INVARIANTS.md` r700; `CONTRIBUTORS.md` PR #688; `MANIFESTS.md` r700 row;
`benchmarks/2026-12-30-pr688-q8-arena-copy.md`; `DIAGNOSTIC.md`/`ENVIRONMENT.md` §82; `scripts/README.md`
gate 82; `WORKLOG.md` 261230.008; this resolution and the PR's original patch/logs preserved here.
