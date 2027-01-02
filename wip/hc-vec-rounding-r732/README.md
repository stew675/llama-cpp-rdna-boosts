Thank you for keeping the release current with upstream so quickly, and for the explicit `dsv4_mul_rn` / `dsv4_add_rn` helpers in `dsv4-hc.cu`: having the intended rounding written out in the scalar kernels made this easy to find. Flagging it in case it's useful; nothing here is urgent for us.

**What we saw.** The 2836c22f3 base brought in upstream's vectorized hyper-connection kernels, `dsv4_hc_pre_vec` and `dsv4_hc_post_vec`, which run from 32 tokens up. They and the release's own kernels meet in two places:

1. **Rounding.** The vectorized kernels use plain `a*b + c`, which HIP clang contracts to an FMA. The scalar kernels and the combined `DSV4_HC_POST + RMS_NORM + MUL` kernel round every multiply and add. So from 32 tokens up, `GGML_CUDA_HC_POST_RMS=0` gives slightly different output from the default, and batches below and above 32 tokens round differently.
2. **BF16 copies.** `dsv4_hc_pre_cuda` can register a BF16 copy of its output, or take inputs that exist only in BF16, and then take the vectorized path, which handles neither. This one is from reading the code: we have no run that fails because of it.

**What the patch does.** The vectorized kernels use the same helpers in the same order as the scalar ones, and the pre kernel leaves the BF16 cases to the scalar kernel. One file, +16 / -12.

**Results.** r732, 2x R9700 (gfx1201), ROCm 10.2, `-sm tensor`, q8_0 KV, wikitext-2, 8K context. Full-logit KLD of `GGML_CUDA_HC_POST_RMS=0` against the same build's default:

| model | r732 | r732 + patch |
|---|---|---|
| Qwen3.8-Flash-Next UD-IQ4_XS, `--n-cpu-moe 48`, `-ub 4096`, 1 chunk | 0.015585 ± 0.000792, same top token 97.2 % | 0.000000, 100 % |
| the same model cut to half its layers, IQ3_XXS, `-ub 2048`, 3 chunks | 0.272700 ± 0.003517, same top token 51.5 % | 0.000000, 100 % |

The first row is the realistic size. The half-depth model is only a detector: its output is meaningless (PPL about 30,000) and it amplifies any rounding change. Rerunning the default against its own base gives 0.000000 for both models, with and without the patch.

- On our r720 build (the release plus our own patches) the half-depth comparison was 0.000000 too. With this patch, r732 gives the same PPL as that build again (29546.7310; stock r732: 31591.1486).
- **Default output changes** for models with these ops, since the pre kernel runs by default. On the full model PPL is 2.0329 on r732 and 2.0585 with the patch. That is one chunk with an error of ±0.05 on each, so we read it as a rounding change and don't claim better or worse quality.
- Prefill speed, `llama-bench` pp4096 on the half-depth model, order r732 / patch / patch / r732: 6865 / 6928 / 7031 / 7044 t/s. No slowdown seen beyond the run-to-run spread (about 2.6 %).
- `test-backend-ops`: `DSV4_HC_PRE` 30 / 30 and `DSV4_HC_POST` 34 / 34, with and without the patch. They pass on stock because the difference is within their tolerance.
- No GPU faults.

**Not covered.** RDNA3, other models with these ops, and the affine and BF16-typed variants beyond what the op tests reach. Two other spots, `dsv4_hc_weights_f32` and the scale kernel in `scale.cu`, can still be contracted; they don't depend on the token count, so we left them alone.

**Reproduce**

```
llama-perplexity -m MODEL -f wiki.test.raw -c 8192 --chunks 1 -ngl 99 -fa on -sm tensor --n-cpu-moe 48 \
  -ctk q8_0 -ctv q8_0 -b 4096 -ub 4096 --kl-divergence-base base.kld
GGML_CUDA_HC_POST_RMS=0 llama-perplexity (same arguments) --kl-divergence
```

One commit on r732, tree `7541cb1b5a33` -> `00a1eea6b6a4`. Logs are in `logs/`. If you'd prefer to leave upstream's kernels as they are, switching the vectorized path off for these ops would be an alternative; we're glad to test that, or anything else that would help.
