# PR #683 resolution -- RDNA3_0 split-key attention serves short-read batches up to 48 tokens (r687, 2026-12-29)

**Outcome:** accepted and integrated into existing block `0016` (`ggml/src/ggml-cuda/fattn-prefill-rdna3.cu`,
`tests/test-backend-ops/attention.cpp`).  No block added, renumbered or retired; no CLI option, environment
variable, `#define` or default added.  The PR branch was merged into `main` (`7eca3b4e`) for the formal merged-PR
acknowledgement, then the change was folded into block `0016` and the submission directory moved whole here (no
stub).

## What the PR proposed

`P3_MAXQ_DEC` (the widest batch served by the RDNA3_0 head-128 GQA-16 split-key attention path `p3_decode`,
q8_0 K/V and the opt-in iq4_nl K/V) was raised from **8** to **48** tokens; the kernel is unchanged and the other
edits are comments.  Batches of 9..48 tokens previously took the generic attention kernel; prefill at
`Q >= P3_MINQ = 192` keeps the single-part prefill path and 49..191 tokens still take the generic kernel.  The
PR's rationale is ngram drafts wider than 8 tokens and short follow-up reads; its own measurements were on one
7900 XTX (ROCm 10.1, Glimmer 1.5 30B UD-Q4_K_XL, q8_0 KV).

## Independent assessment (gfx1100 `fingon` / ROCm 10.2 unless noted)

The claims reproduce:

- **Single-pass timing** (ms per `llama_process` call, stock r686 -> patched, median of 30 timed repeats after 10
  warmups, `wide.cpp` as submitted, Glimmer 30B Q4_K_XL, q8_0 KV, S = stock / P = patched):

  | tokens | P=2K S -> P | P=16K S -> P | P=48K S -> P |
  |---:|---|---|---|
  | 8 (same kernel) | 28.2 -> 28.1 | 29.6 -> 29.6 | 32.2 -> 32.3 |
  | 9 | 32.8 -> **29.2** | 38.6 -> **30.8** | 49.7 -> **33.7** (-32 %) |
  | 16 | 33.8 -> **31.2** | 39.7 -> **33.5** | 51.0 -> **37.3** (-27 %) |
  | 24 | 56.6 -> **55.2** | 63.9 -> **58.4** | 76.7 -> **63.9** (-17 %) |
  | 32 | 56.9 -> **56.2** | 65.7 -> **60.5** | 78.5 -> **67.3** (-14 %) |
  | 48 | 72.5 -> 71.5 | 83.2 -> **78.0** | 95.3 -> **88.3** (-7 %) |

  Widths 64/96/128/160/191 stay flat (the 64-token crossover and the 5-7 % loss at 96 reported by the contributor
  reproduce as flat-to-small).  The contributor's server table (-2.4..-2.5 % per writing pass, -5..-6 % on 13-45
  new-token reads) was not re-run here; the pass-time rows above are its mechanism.
- **Numerical fidelity (default-on numeric policy, family-switch).**  Glimmer 30B Q4_K_XL, q8_0 KV, pin
  `ROCBLAS_USE_HIPBLASLT=0`, `--family-switch --ab "GGML_CUDA_DEC_ATTN_RDNA3=0 GGML_CUDA_PP_ATTN_RDNA3=0"`
  (same-kernel ub 256 control; ctx 512 chunks 1 for the decode/short-read arms, ctx 2048 chunks 1 for prefill):

  | arm | base PPL | mean KLD | same-top-p | control KLD / top-p |
  |---|---:|---:|---:|---|
  | ub 1024 (prefill, unchanged) | 6.2969 | 0.000417 | 98.827 % | 0.000420 / 98.827 % |
  | ub 8 (decode/verify, unchanged) | 4.7927 | 0.000439 | 98.824 % | 0.000517 / 98.824 % |
  | **ub 16 (new reach)** | 4.7906 | **0.000428** | **98.431 %** | 0.000536 / 99.216 % |
  | **ub 48 (new reach)** | 4.7790 | **0.000344** | **99.608 %** | 0.000462 / 99.608 % |

  All four PASS the 0.005 / 98.0 % limits and the candidate is no worse than the same-kernel reordering control.
- **Op matrix.**  `test-backend-ops -o FLASH_ATTN_EXT` 8121/8121 on gfx1100 (r686 was 8103/8103; the +18 are the
  added short-read cases) and 8185/8185 on gfx1201.
- **The kernel is untouched; the change is a dispatch threshold.**  The W=1..8 decode/verify band is byte-for-byte
  the same path and `test-logits-width-probe` still PASSes with identical hashes; the PR's width-probe claim is
  therefore true but vacuous for the new 9..48 range (the probe only tests W=1..8, and the model's non-attention
  kernels already use different width bands at 9 and 17).  The delivery closes that gap with op-matrix cases for
  widths 9/16/32/48 (packed finite-bias+hole and derived masks, multi-stream 16) on both q8_0 and iq4_nl, and the
  ub 16 / ub 48 KLD points above as the reach/numeric oracles.
- **Scratch memory.**  `p3_decode` allocates `n_parts * nelements(dst)` floats: for Glimmer's 32 query heads and
  the fixed 96-part split that is ~1.5 MiB per token (~72 MiB at 48 tokens, small `meta` aside), a per-graph
  pool transient on the VMM stack rather than a per-width retained buffer.  Disclosed by the PR; acceptable for a
  0.3 % transient on a 24 GiB card.
- **Scope.**  RDNA3_0 only (`__gfx1100__`/`1101`/`1102`/`1103` + `GGML_CUDA_CC_IS_RDNA3_0`): inert on gfx1201
  and gfx1151.  The `GGML_CUDA_DEC_ATTN_RDNA3=0` kill switch still disables the whole decode/verify/short-read arm
  (and `GGML_CUDA_PP_ATTN_RDNA3=0` the whole kernel); the iq4_nl extension stays opt-in default OFF with its
  existing lossy numeric rows.

## Adaptations made during integration

- `fattn-prefill-rdna3.cu`: `P3_MAXQ_DEC = 48` and the updated comments (kernel unchanged).
- `tests/test-backend-ops/attention.cpp` (block `0016`): short-read band cases for widths 9/16/32/48, packed
  (finite bias + interior hole) and derived masks, for `q8_0` and `iq4_nl` in the KV-cache layout, plus
  multi-stream width 16; the pre-existing prefill and 1/4/8 cases are kept.
- `scripts/numeric-defaults.tsv`: rows `r687-dec-attn-rdna3-ub16` and `r687-dec-attn-rdna3-ub48` added beside
  `r638-dec-attn-rdna3` (same family-switch mechanism, new reaching widths).
- Docs `DIAGNOSTIC.md` / `ENVIRONMENT.md` §8, `MANIFESTS.md` gate 84, `patches/README.md` 261229.002,
  `INVARIANTS.md` r687, `GREEDY-PURITY.md` §143, `CONTRIBUTORS.md` PR #683, `benchmarks/2026-12-29-pr683-attn-dec48.md`,
  `WORKLOG.md` 261229.002.

## Validation

Tree `c4ed3ea7f53dcf2842bccda232ea7fe383247636` (derived tip `ee902e039`, release `v20-96585a55b-r687`): `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 0 new, hub churn 0, credit 66 handles / 263 rows / 0 debt, numeric register 83 rows); `check-credit.sh` PASS; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); `check-gpu-faults.sh` clean; `gate-optional-build.sh` SKIP (0 optional).  Gate 84 PASS on gfx1100 (`fingon`, full matrix incl. iq4_nl + op matrix 8121/8121) and gfx1201 (inertness; op matrix 8185/8185); gate 50 default PASS on gfx1100 (`Q5K=0 FA=0 IQ4=0`, q5_K/FA hsk256/iq4_nl op subsets).  Prefill-logit: canonical gfx1201 **0.000000 / 100.000 %**; gfx1100 Glimmer q8_0 family-switch ub1024 0.000417 / 98.827 % (control 0.000420 / 98.827 %), ub8 0.000439 / 98.824 % (control 0.000517 / 98.824 %), **ub16 0.000428 / 98.431 %** (control 0.000536 / 99.216 %, base PPL 4.7906), **ub48 0.000344 / 99.608 %** (control 0.000462 / 99.608 %, base PPL 4.7790).  Coherence: gfx1201 Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1-GPU layer + 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`.  MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, draft-mtp n3 vs none): `none == draft-mtp` all axes R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`; acceptance 0.75801 / 0.71993 / 0.87874 / 0.99462; rates 112.7->212.2 / 110.2->199.6 / 112.5->236.6 / 112.6->259.6 t/s.  `llama-batched-bench` `-npp 16 -ntg 32 -npl 1,4,8` rc 0.  Cross-arch whole-set `all` builds rc 0 at tree c4ed3ea7 on gfx1100 (`fingon`) and gfx1151 (`halo`); GPU journals clean on soar/fingon/halo.  Gate evidence recorded on tree c4ed3ea7 for all of the above.
