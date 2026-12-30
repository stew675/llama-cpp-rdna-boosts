# PR #689 resolution -- few-row WMMA Q8_1 cache key layout, 2-rank gather scratch cap, std::exp (r698, 2026-12-30)

**Outcome:** accepted and integrated into existing blocks `0006` + `0016` + `0019` by last-touch ownership.
No block added, renumbered or retired; no new CLI option, `#define`, environment variable or `TODO`.  The PR is
merged into `main` for the formal merged-PR acknowledgement, and the submission directory is preserved here
whole (no stub).

## What the PR proposed

Three independent fixes in `wip/r693-two-fixes-r694/`:

1. **Few-row WMMA Q8_1 cache key layout.**  `ggml_cuda_mul_mat_q_few_wmma()` (`ggml/src/ggml-cuda/mmq-few.cu`)
   passed the constant `layout=2` to `q8_1_cache_get()`, while `quantize_mmq_few_wmma_q8_1_cuda()` stores the
   sums as DS4 for Q4_K/Q5_K and D4 for Q6_K/IQ4_NL.  When one `src1` tensor feeds both families in a graph,
   the second launch reused the first layout's buffer.  The patch keys by `2 + mmq_few_ds_layout(src0->type)`
   (2 = D4, 3 = DS4).
2. **2-rank gather scratch.**  `ggml_backend_cuda_comm_all_gather_tensor()` (`ggml/src/ggml-cuda/ggml-cuda.cu`)
   grew the single-round receive scratch to the whole slice (up to 64 MiB) at every rank count, though the
   default 2-rank F32 gather is the direct-write path and reads no receive scratch; old buffers are retained
   until teardown.  The patch restricts the growth to `n > 2`.
3. **`tests/test-moe-kq-i8-q50-q80.cpp` uses `std::exp` instead of the non-standard `std::expf`.**

Contributor measurements: Qwen4-35B-A3B Q4_K_M short prompts (`~20..60` tokens) wrote `3333...` on r692/r693,
normal text at 7 prompts 5..14857 tokens with the key fix; 2x R9700 Flash-Next UD-IQ4_XS `-ub 4096` OOMed at a
260K prompt on r693, completed with the scratch fix, 228 MiB less VRAM per GPU; 3 ranks unchanged.

## Independent assessment

**Both defects reproduce on r697 and the root causes are exact; the PR is sound and needed only small polish.**

- **Cache key:** on r697, Qwen3.8-27B `UD-Q4_K_M` (whose attention layers mix Q4_K DS4 and Q6_K D4
  projections sharing the attention-norm `src1`) at a 16-token raw `llama-completion` prompt
  `The capital of France is the city of` read `3333333333333333`.  With the fix the same arm reads the same
  normal 16-token text as `GGML_CUDA_RDNA_FEW_WAVES=0`, and gate 85 now pins this arm.  Note: the local
  Qwen4-35B-A3B Q4_K_M file does not carry dense Q4_K/Q6_K projections (its Q4_K tensors are all `_exps`), so
  the contributor's exact model file was not the local reproducer; the mechanism is type-driven and reproduced
  on the Qwen3.8 mixed-type file.
- **Scratch cap:** on r697, 2x R9700 Flash-Next GSQ-IQ3_XXS `-ub 4096` grew the all_gather scratch from
  13.39 to 53.55 MiB per buffer per device (three buffers, old retained) even while the
  `direct-write F32 gather (2 ranks, no receive scratch hop)` line fired.  With `n > 2`, the scratch stays at
  13.39 MiB and the direct-write census still fires; 3+ ranks keep the single-round growth.  The comment was
  adapted to say the growth is the 3+-rank buffered gather's, rather than implying 2 ranks never use scratch.
- **`std::exp`:** the host oracle builds and passes with the standard overload.

**Adaptations made here:**

1. Named the layout key in `mmq-few.cu` (`q8_layout = 2 + (int) mmq_few_ds_layout(src0->type)`) with the
   DS4/D4 collision explained at the call site.
2. Kept the PR's `n > 2` condition in `ggml-cuda.cu` with a comment naming the retired-buffer cost; this
   matches the existing 3+-rank documentation of `GGML_SEQPAR_GATHER_FULL_SCRATCH`.
3. Added two regression arms so neither class can regress silently:
   * gate 85 `scripts/gate-rdna-verify-step.sh` mixed-layout cache-key arm (Qwen3.8-27B Q4_K_M 16-token raw
     text == `GGML_CUDA_RDNA_FEW_WAVES=0`; stdout compared without stderr timing noise);
   * gate 12 `scripts/gate-seqpar.sh` arm 4b at `-ub 4096`, requiring the 2-rank all_gather scratch to stay at
     the 24 MiB base cap and the direct-write census to fire.
4. Re-recorded the gate-seqpar prefill-logit OFF base from the pre-change r697 tree (`build 1dce914f4`,
   base PPL 2.8518): the cached base was from r688 (2026-12-29 11:56, base PPL 2.8502) and r695/r696's
   default-on prefill changes made the r698 OFF arm read KLD 0.011507 against it.  Against the r697-recorded
   base, both `LLAMA_SEQPAR=0` and the default exact F32 wire read 0.000000 / 100.000 %.
5. Ran gate 82 `gate-q8-1-cache-lifetime.sh` with the local Qwen4 `GSQ-RCO-Q4_K_S` model (the script's default
   `GSQ-RCO-IQ3_XXS` file is not on this box).

## Integration

Merged PR #689 into `main` (`Merge pull request #689 from briansp2020/wip/r693-two-fixes-r694`), moved
`wip/r693-two-fixes-r694/` whole to this archive directory, and folded the source changes with
`scripts/fold-into-blocks.py --fix-whitespace` onto the r697 chain (`base` `96585a55b`, old tip `1dce914f4`,
new tree `c30d3940cdb851deff81baa6ac8f6ba10e88c308`, derived tip `6bf43c317`):

| block | file | change |
|---|---|---|
| `0006` | `tests/test-moe-kq-i8-q50-q80.cpp` | `std::expf` -> `std::exp` (4 sites) |
| `0016` | `ggml/src/ggml-cuda/mmq-few.cu` | Q8_1 cache key includes DS layout |
| `0019` | `ggml/src/ggml-cuda/ggml-cuda.cu` | full-scratch growth requires `n > 2` |

Patches regenerated with `make-patches.sh`; `release.json` derived as `v20-96585a55b-r698` (base
`96585a55b`, tree `c30d3940cdb851deff81baa6ac8f6ba10e88c308`, derived tip `6bf43c317`, 20 official + `0300` =
21 default blocks, 0 optional).

## Validation on tree `c30d3940cdb851deff81baa6ac8f6ba10e88c308` (derived tip `6bf43c317`)

- `scripts/validate-set.sh` **PASS** (strict 21/21 fresh-tarball apply, whitespace OK, closure 17 within
  ratchet 32, block syntax 73 within 76, rung reconciliation 0 unexplained / 0 moved / 0 new, hub churn 0,
  credit 67 handles / 268 rows / 0 debt, numeric register 97 rows).
- `scripts/gate-rdna-verify-step.sh` (gate 85) **PASS** -- mixed-layout cache-key arm PASS, census / op matrix
  / derived reuse / width probe / DFlash text `9c7d38614880`, GPU journal clean.
- `scripts/gate-seqpar.sh` **PASS** -- OFF and default exact F32 wire 0.000000 / 100.000 % against the
  r697-recorded OFF base, ON==OFF `91ef8940d66e`, arm 4b max all_gather scratch 13.39 MiB (cap 24 MiB),
  BF16 wire == round-only control 0.011538 / 96.716 %, inertness/floor/relaxed-tensor PASS.
- `scripts/gate-rdna-few-waves.sh` (gate 80) **PASS** -- q4_K/q5_K/q6_K/iq4_nl op matrix both arms, width
  probe identical, DFlash text `9c7d38614880`.
- `scripts/gate-q8-1-cache-lifetime.sh` (gate 82) **PASS** on Qwen4 GSQ-RCO-Q4_K_S -- PPL 3.7950 +/- 0.40920,
  two CLI hashes `0c07985c4e22`, `MUL_MAT_OFFSET_VIEWS` 24/24.
- `test-backend-ops -o MUL_MAT` q4_K/q5_K/q6_K/iq4_nl PASS; `test-moe-kq-i8-q50-q80` PASS.
- Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; coherence Qwen3.5-4B Q8_0
  `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor).
- MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M (1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`,
  draft-mtp n3 vs none): `none == draft-mtp` all axes R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`,
  C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`.
- `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` (Qwen3.8-27B Q8_0, 3-GPU tensor, q8_0 KV) rc 0.
- Whole-set clean `~/bin/build-llama-rocm` (`CLEAN=1`) rc 0; `check-shlib-symbols.sh` 16/16;
  `check-gen-docs.sh` OK; `check-credit.sh --strict` PASS; `check-offline-tests.sh` PASS (4
  environment-exempt); `gate-optional-build.sh` SKIP (0 optional); `check-gpu-faults.sh` clean for the session
  window from 07:00.
- Cross-arch gfx1100/gfx1151 builds and execution were not run (`fingon` and `halo` unavailable); the change
  is a cache-key/scratch-condition fix plus a host-test `std::exp`, with no architecture-specific code.

## Records

`patches/README.md` 261230.003; `INVARIANTS.md` r698; `GREEDY-PURITY.md` §150; `DIAGNOSTIC.md`/`ENVIRONMENT.md`
§21; `MANIFESTS.md` r698 row; `CONTRIBUTORS.md` PR #689; `benchmarks/2026-12-30-pr689-few-row-cache-gather-scratch.md`;
`WORKLOG.md` 261230.003/.004; this resolution and the PR's original patches/logs preserved here.
