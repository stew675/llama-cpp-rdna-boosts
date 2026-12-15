# PR #528 — resolved: PROMOTED into block `0006` at r530

The submission (`wip/fix-pr492-pr497-iq4nl-exact-i8-r527/` in PR #528, `@zhq445078388`) was assessed,
**accepted** and folded at release `v19-8e821c729-r530` (`base 8e821c729`, default tree
`f3f4a34bb6d65ea3b6379dc5de8171b336e8f00f`, optional tree `b4bf0a2971eb7b142d77b93cf9e5db76368a021d`).

| what | where |
|---|---|
| the block note | `patches/README.md` 261215.005 amendment + block `0006` |
| the switches / census | `DIAGNOSTIC.md` §10.7 (`GGML_CUDA_MMB_IQ4NL_I8[_GLU|_MIN_T]`) |
| the catalogue row | `ENVIRONMENT.md` §10.6 |
| the measured record | `benchmarks/2026-12-15-pr528-iq4nl-i8-dense.md` |
| the contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #528, `register`) |
| the engineering facts | `INVARIANTS.md` r530 |

## What was submitted

A one-commit patch (`ggml/src/ggml-cuda/mmb.cu` `+584 / -2`, `tests/test-backend-ops.cpp` `+1`) against the r527
tree (`11718c9d8415`, the r529 mmb.cu blob differs only by the PR #526/#527 guards/cache-key fixes, and the
patch applies cleanly with offsets to r529).  It adds RDNA4 default-on exact per-32 `Q8_1 x IQ4_NL`
INT8-WMMA dense GEMM (`mmb_iq4nl_exact_gemm_kernel<128,128>` / `<64,64>`) and fused dense
`gate+up+SwiGLU` (`mmb_iq4nl_exact_glu_kernel`), reusing PR #501's exact per-32 `Q8_1` activation quantizer/cache
and unpacking the native `block_iq4_nl` nibble codebook through 3x `v_perm_b32` into signed int8.  It intercepts
ahead of the RDNA4 `mmb_tall_shape` 7-bit BF16 path, is subordinate to `GGML_CUDA_MMB=0` and to the opt-in
`MMB_I8=1` / `MMB_FP8=1` arms, and has `GGML_CUDA_MMB_IQ4NL_I8` (default 1), `_IQ4NL_I8_GLU` (default 1),
`_IQ4NL_I8_MIN_T` (default 128) plus `MMB_IQ4NL_CENSUS` under `GGML_CUDA_MMB_LOG=1`.

## Assessment

The code is correct and needed no functional correction; its claims reproduce in substance:

- **Exactness**: on `Qwen3.8-27B-IQ4_NL` (16.24 GiB standard file, ctx 512 / chunks 10 / `-ub 512`),
  `gate-prefill-logits.sh --ab "GGML_CUDA_MMB_IQ4NL_I8=0"` reads **mean KLD 0.000000 / same-top-p 100.000 %**
  (base PPL 7.4023); fused vs unfused (`--ab "..._IQ4NL_I8_GLU=0"`, chunks 4) **0.000001 / 100.000 %**; one
  greedy hash (`171 chars sha=c04477909872`) across default / `_IQ4NL_I8=0` / `_GLU=0` / `MMB=0`.
- **Op correctness**: `test-backend-ops MUL_MAT type_a=iq4_nl` **93/93** (and `MIN_T=16` **93/93** with
  `dense_128=2 dense_64=7` as submitted), `MUL_MAT_FUSION iq4_nl` **1/1**, `MUL_MAT Q8_0` **127/127**.
- **Speed**: `llama-bench pp512/pp2048/pp4096` **+4.5 %** on the standard 27B IQ4_NL file (the contributor's
  15.01 GiB all-IQ4_NL requant measured +9.7..11.2 %, the larger share being IQ4_NL layers).
- **Cross-arch**: gfx1100/gfx1151 `mmb.cu` compiles clean (0 warnings); runtime inert on both (`fingon`
  default text == `_IQ4NL_I8=0` `47 chars sha=49bf8044ec4b`; `halo` `53 chars sha=79227717415b`).

Three claim-scope notes were recorded rather than treated as defects:

1. **The tall-shape BF16 regression needs an IQ4_NL `ssm_alpha`/`ssm_beta`.**  The local standard
   `Qwen3.8-27B-IQ4_NL` keeps those weights **F32**, so r529 default vs `MMB=0` at `-c 2048 --chunks 4 -ub 2048`
   reads mean KLD `0.000000` (base PPL 6.2448); the `0.016157` / max `19.05` row is the contributor's 15.01 GiB
   all-IQ4_NL requant's.  The mechanism is real in the code (`mmb_tall_shape` takes IQ4_NL
   `M<=384,K>=4096,T>=2048` into the BF16 tile, and the exact predicate is checked ahead of it).
2. **`M >= 16` leaves `M=4` (qwen4exp `hc_*_inject`) on its pre-existing path**, matching `tall_min_m=16`.
3. **`MMB_IQ4NL_CENSUS` is not silent on every non-RDNA4 prompt**: a long prompt prints nothing (generic MMB
   handles it there), but a prompt in `[128, mmb_min_t)` prints the `non_rdna4` fallback line, exactly as
   `MMB_Q80_CENSUS` does.

## What the fold did

- Folded into block `0006` only (the PR's `mmb.cu` applied as submitted; blocks `0007`-`0300` replayed strictly;
  closure 11, block syntax 76 unchanged); the block commit message carries a PR #528 paragraph.
- **Added four `MUL_MAT type_a=iq4_nl` eval cases** (`m=48,n=257,k=320`; `m=193,n=257,k=320`;
  `m=128,n=128,k=64`; `m=1024,n=1024,k=64`): at the default `min_t=128` the pre-existing eval cases never
  reached the dense kernels (`gemms=0`), and the submission's single fusion case exercised only the fused lane.
  With the additions `MUL_MAT type_a=iq4_nl` reads **97/97** default (`gemms=4 dense_128=1 dense_64=3`) and
  **97/97** at `MIN_T=16` (`gemms=13 dense_128=3 dense_64=10`).
- Optional `0100` re-cut on the new default tree: sha256
  `9bba6661966a41c89005eb8c742ff3e033e2bd05f2940a1b3a731b3fdc2bb56e`, tree
  `b4bf0a2971eb7b142d77b93cf9e5db76368a021d`.
- Verified on gfx1201 / ROCm 10.2 (tree `f3f4a34b...`): whole-set `all` build clean; `validate-set.sh` OK;
  `check-shlib-symbols` 16/16; `check-offline-tests` PASS (4 environment-exempt); `check-gen-docs` ok;
  `check-windows-paths` 6296; `gate-optional-build` PASS (all, 16/16 shlibs); coherence `111 chars
  sha=7e6229b260f6`; canonical `gate-prefill-logits` 0.000000 / 100.000 %; `test-backend-ops MUL_MAT_ID`
  1527/1527; `gate-mmb-fp8 --skip-kld` and `gate-mmb-i8 --skip-kld` PASS; GPU-fault scan clean.
- The contributor's Windows/gfx1201 arms remain theirs.
