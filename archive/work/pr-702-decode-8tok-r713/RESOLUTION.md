# PR #702 resolution -- RDNA3_0 decode attention 8 tokens per block (r713, 2026-12-31)

**Submission.** Contributor PR #702 (`@briansp2020`, branch `wip/dec8-gfx11-r711`), one patch
`0001-ggml-cuda-RDNA3-decode-attention-8-tokens-per-staged-tile.patch`, one file
(`ggml/src/ggml-cuda/fattn-prefill-rdna3.cu`, +326/-30), cut against r711 tree `a0ae2727...` (applies
unchanged to r712 tree `15e297af...`).  The submission merged into `main` (`d47ef24d`) for the formal
merged-PR acknowledgement and the whole directory was moved here (no stub).

**What it does.**  On gfx1100 the already-delivered RDNA3_0 head-128 GQA-16 q8_0 `p3_attn` decode/verify
kernel (1..48 tokens, `GGML_CUDA_DEC_ATTN_RDNA3` / `GGML_CUDA_PP_ATTN_RDNA3`) handled 4 tokens per block,
so a 5..8-token draft verify step loaded and dequantized every K/V tile twice.  Now:
- for 5..48 tokens a block handles 8 tokens (sharing each staged K/V tile) on gfx1100/gfx1101 (gfx1102 and
  gfx1103 have 128 registers per wave with 8 waves per SIMD and stay on 4 tokens, `cc <= GGML_CUDA_CC_RDNA3 + 1`);
- for packed masks at <= 12K cells (`P3_PRE = 4` parts) a block reads the mask first and skips tiles no token
  of the block sees (sliding-window layers);
- for 5..48 tokens the unnormalized partial sums of a part where a token sees no key are not stored (`meta`
  sum of `-0` marks the row), and a new 32-lane `p3_combine` kernel adds the stored parts in the same
  part-by-part order as `flash_attn_combine_results` (also publishing the same Q8_1 output copy);
- batches of 1..4 tokens keep the 4-token blocks and the generic combine kernel; no new switch (the
  existing `GGML_CUDA_PP_ATTN_RDNA3=0` / `GGML_CUDA_DEC_ATTN_RDNA3=0` remain the kill switches).

**Assessment -- accepted; ideas and code sound, bit-identical, verified on gfx1100.**
The arithmetic is exact against the prior kernel: the 8-token blocks only change which tokens share a staged
tile; `nob_m` skips adding a zero mask bias (identical for finite `s`; a zero bias add is exact); the
`p3_combine` numerator/denominator accumulate the same scaled part sums in the same increasing-part order and
the same `expf(meta.x - kqmax)` scale as `flash_attn_combine_results`, with the same `fattn_normalize`
0/0 -> 0 rule and identical Q8_1 rounding.  Our review found no correctness gap; gfx1102/gfx1103 compile the
4-token path only (as disclosed), and gfx1201/gfx1151 compile the whole RDNA3_0 kernel out (`P3_RDNA3 = 0`).
```
Independent verification here (tree `9a1316a342a01b194d143c42a09b082df5e00893`, derived tip `8441ddc85`,
ROCm 10.2; gfx1100 `fingon`, gfx1201 `soar`, gfx1151 `halo`):
- Two-tree `llama-perplexity --kl-divergence` (pre-change r712 vs r713, Glimmer 30B UD-Q4_K_XL, q8_0 KV,
  pin ROCBLAS_USE_HIPBLASLT=0): ctx 512 chunks 1 `-ub 4/5/8/16/48` mean KLD **0.000001 / 0.000000**
  (self-noise class, same-top-p 100.000 %); prefill ctx 2048 chunks 1 `-ub 1024` **0.000000 / 100.000 %**.
- Greedy text identical to r712: 9B Q8_0 `116 chars sha=0fcee4c7c9cb`; Glimmer plain = draft-dflash2
  n-max 7 `559 chars sha=7548ba5d5a4e` (the 8-token verify width); `test-logits-width-probe` KV=q8_0
  P=256 and P=4096 PASS with identical arm hashes.
- `test-backend-ops -o FLASH_ATTN_EXT` **8237/8237** gfx1201 and **8173/8173** gfx1151 (+16 wide-band
  cases added); gate 84 PASS on gfx1100 (full op matrix + iq4_nl opt-in + switches + width probe + text)
  and inert on gfx1201/gfx1151 (text `b5c2b418ada4` all arms).
- Op perf (`test-backend-ops perf`, gfx1100, q8_0 cache, kv=32768): Q=8 **100.28/102.79 -> 85.65/86.05 us**
  (-15.5 %); Q=32 **327.93/326.22 -> 288.46/289.75 us** (-11.8 %); real-model `llama-bench` Glimmer
  pp2048 1158.8..1157.5 -> 1158.5..1158.2 t/s, pp512 1172.9/1169.7 -> 1174.0/1173.9 t/s, tg128
  48.56/48.55 -> 48.39/48.40 t/s (flat; the op-matrix prefill case with random finite mask biases reads
  +0.5..1.3 % slower, real causal-mask prompts flat, as the PR disclosed).
- No GPU faults on any box; full release validation in `WORKLOG.md` 261231.016.
```

**Adaptations made during integration.**
- Extended `tests/test-backend-ops/attention.cpp` (block `0016`) with the wide-band **Q=5..8** packed
  (`mask_hole`) and derived op-matrix cases for both `q8_0` and `iq4_nl` (partial 8-token blocks 5..7 and a
  full 8-token block with the packed-mask hole skip), so the new path is covered by gate 84's op matrix and
  by the release op matrix on all three boxes (+16 cases: 8237 gfx1201 / 8173 gfx1100+gfx1151).
- Added numeric register row `r713-dec-attn-rdna3-8tok` (`exact`, 0.000000 / 100.000 %).
- Folded by `scripts/fold-into-blocks.py` (last-touch, no `--fix-whitespace` needed) onto r712
  (`base` `96585a55b`, old tip `c6e07529b`): both files land in block `0016`; no block
  added/renumbered/retired, `0300` unchanged, no new env var/option/`#define`/TODO.
- Release `v20-96585a55b-r713`, tree `9a1316a342a01b194d143c42a09b082df5e00893`, derived tip `8441ddc85`.

**Records.** `benchmarks/2026-12-31-pr702-decode-8tok.md`; `patches/README.md` 261231.016;
`INVARIANTS.md` r713; `CONTRIBUTORS.md` PR #702; `WORKLOG.md` 261231.016; `wip/CAMPAIGNS.md`.
