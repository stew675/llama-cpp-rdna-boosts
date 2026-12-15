# `beta/fused-glu-q8-sum` — the fused MoE gate/up+GLU kernel stores the Q8_1 block sum the way `quantize_q8_1` does

**One sentence:** block 06's 1-token fused gate/up+GLU kernel (`mul_mat_vec_q_moe`, `mmvq-moe.cu`) publishes the
down projection's Q8_1 input, but wrote each block's `s` as the raw float sum of the 32 values, where
`quantize_q8_1` stores d x (sum of the quantized values) since upstream `8fc037672` (#31247); down weights whose
dot product reads that stored sum then saw a slightly different activation than the unfused path.

> **Status (2026-12-13): beta candidate, RE-CUT against r513** (`v19-8e821c729-r513`, tree `ba30d475`; r513 smoke 2026-12-13 vs the r509 cut: identical decode text, draft acceptance and image fingerprint, same speed; r509 checks 2026-12-13, all seven candidates stacked, QFN: KLD gate vs the r473 cut 0 at widths 1/4/256/512 (placement and doorbell-only arms, explicit and companion defaults; run on `752d4ccb9`, before the guard-only audit fixups), then on the final tree: decode text md5 `b315f659`, wide-read fingerprint `bc428b8b` and image fingerprint `e4590df507bd` all equal to the r473 cut; no agentic pass on r509; this candidate's kernel is on the 1-token path of those checks (its launches were not counted)).  Earlier: re-cut against r473 on 2026-12-10 (`v19-8e821c729-r473`; first cut 2026-12-04 on r419).
> r473 still has the raw float sum (read in `mmvq-moe.cu`); the re-cut patch is the same two lines.  **Not re-measured on
> r473**: the numbers below are from the r419 cut.  Default path, no new switch
> (`GGML_CUDA_MOE_GLU_Q8=0` still turns the whole fused publish off).  Independent of the other candidates (no common file; applies alone).  Contributed by Andrew Ward (GitHub `ioctlLR`), who is the patch's
> author.  Nothing here is part of `patches/`, `release.json` or `rdna-boosts-all.patch`.  On promotion it belongs
> to block 06 (the MoE family); that is the maintainer's decision.

## Files

| file | what | sha256 |
|---|---|---|
| `fused-glu-q8-sum.patch` | the fix: 1 file, `ggml/src/ggml-cuda/mmvq-moe.cu`, +2/−2 | `95e797b8ecfdce80403944491ff0d2a71c7f08938aad623f4b05207d07de7c79` |

`git am` on the r513 tip (`4dcf295bd`) -> tree **`bc08fe83aad50d28c2f60ef013721ea7d110ad08`**.
`apply-all.sh --include-beta` applies it first (filename order), then the other six candidates, and gives
**`30dae08e1db5dcff7e6bf977da57ed6d8eb72d9b`** (verified on a fresh checkout, 2026-12-14).

## The change

```diff
-                    float sum  = xi;
                     amax = warp_reduce_max<QK8_1>(amax);
-                    sum  = warp_reduce_sum<QK8_1>(sum);
                     const float  d = amax / 127.0f;
                     const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
+                    // d * (sum of the quantized values), as quantize_q8_1 stores it since upstream 8fc037672 (#31247)
+                    const float  sum = d * warp_reduce_sum<QK8_1, true>((int) q);
```

The same code serves the routed and the shared-expert lane (`GGML_CUDA_MOE_SHARED_GLU_Q8`), so both are fixed.

## Who is affected

Only 1-token decode (the fused kernel's width) on MoE models whose **down** weights use a type whose Q8_1 dot
product reads the stored block sum instead of computing it (the Q4_0/Q5_0 family; **measured: Q5_0**).  Qwen3.8-Flash-Next
UD-IQ4_XS has Q5_0 down in 33 of 48 layers.  Qwen3.6-35B-A3B Q4_K_S is unaffected (its Q4_K path sums the
activations itself).

## A/B (2026-12-13, all candidates stacked, r509 cut; the r513 cut gives the same text and speed)

1 x R9700 (gfx1201, 32 GiB), Ryzen 9 9950X3D, 60 GB RAM, ROCm 10.1.0.  Fresh server per arm per round, medians of the
warm rounds (first dropped), `ROCBLAS_USE_HIPBLASLT=0` on every arm, fixed expert map with `GGML_CUDA_HOST_MOE_ADAPT=0`
where placement is on.  QFN = Qwen3.8-Flash-Next UD-IQ4_XS (`-c 131072`, shared Q4_K_M MTP head); Qwen4 =
Qwen4-35B-A3B (unsloth Q8_0 / UD-Q4_K_XL, Q8_0 MTP head).

| model | baseline | result |
|---|---|---|
| QFN | plain r509 and the stack, each fused vs its own unfused run (`GGML_CUDA_MOE_GLU_Q8=0`), width 1, `-ncmoe 32` | plain **KLD 0.0054, 97.99% same top** (the bug is in r509); with the fix **0.000000, 100%** |
| Qwen4 Q8_0 and UD-Q4_K_XL | same, `-ncmoe 12` / `20` | KLD 0 on plain and stack: this model does not reach the affected path |


## Measured (1 x R9700, Qwen3.8-Flash-Next UD-IQ4_XS, `-ncmoe 32`, width 1, 2026-12-04)

KLD against the unfused writer (`GGML_CUDA_MOE_GLU_Q8=0`) as the base, same build otherwise:

| fused writer | mean KLD | 99% | max | same top |
|---|---|---|---|---|
| r419 (raw float sum) | 0.0034 | 0.052 | 0.16 | 98.95% |
| this patch | **0.000000** | — | 0.00006 | 100% |

The beta's own recipe (`BETA-TESTING.md` §2: prose prompt, CPU-expert config, doorbell off), 2026-12-04: pure r419
**0.014080** (max 0.317, same top 94.1%) vs this patch on the r419 three-beta tree **0.000000** (max 0.00005, 100%).  In the
fork's default arena config (no CPU-expert env) both builds read ~0.000001 on QFN: the bug does not show there (why
not was not investigated).

That 0.0034 had been read as QFN's "noise floor" (0.0035-0.004 in earlier KLD gates against other builds); most of
it was this.  Measured in two builds (the r419 `host-moe-doorbell` dev tree, i.e. that cut's `--include-beta` tree, and a
second worktree); the doorbell was on in both, but it does not touch this kernel.

**Not run:** the container matrix, CUDA (the kernel is shared; the fix is arithmetic only), other down types, a
decode-speed A/B (the change replaces one float warp reduction with one int reduction and a multiply), why the arena config shows nothing.
