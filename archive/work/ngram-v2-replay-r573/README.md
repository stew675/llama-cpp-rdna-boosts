# speculative: ngram-v2 drafter and replay rollback as deep as the n-gram draft, ported from rdna-lab (r573)

Two ports from rdna-lab (Chris, @MrLordCat, https://github.com/MrLordCat/llama.cpp-rdna-lab, MIT, commit
`f7013ff7`; design and measurements in its `docs/research/experiments/D169_ngram_v2.md`). The ideas and the original
code are his: both ported patches carry `Co-authored-by: Chris`. Ours is the fit into r571, the test fix below and
the measurements on one RX 9070.

| Switch | What | Default |
|---|---|---|
| `--spec-type ...,ngram-v2` | exact suffix matcher over prompt plus accepted tokens (n_match 12, drafts up to 63), with rdna-lab's agreement rule and re-anchoring; chains with the model drafters like `ngram-mod` | not in any default chain |
| `LLAMA_NGRAM_V2_REPLAY=1` | the recurrent state rolls back by replay as deep as the longest n-gram draft instead of 15, so a partly accepted long n-gram draft is a `seq_rm` on the device, not a host checkpoint, a restore and a second verify; replay archs and `-np 1` only (refuses otherwise, D169 section 13) | off |

## A bug in `test-recurrent-state-depth` on real models (patches 0003 and 0004)

On a real quantized model the test's default gate fails on plain r571, and not because of the rollback. The
reference decodes the accepted prefix in a narrower batch than the verify batch, so it is exact only while the
backend computes both widths with the same kernels:

- MMVQ and MMVF stop at 8 columns (`mmvq.cuh:7`, `mmvf.cuh:6`): a prefix of 8 tokens or fewer behind a verify batch
  of 9 or more is summed in a different order in the reference. The default gate's failures are exactly those cases.
- The dense BF16 `ssm_alpha`/`ssm_beta` matmuls switch kernel at 32 rows (MMVF with F32 activations up to 32, BF16
  paths above: `mm.cu`, `mmvf.cuh`, `mmf.cu`), which the deep sweep crosses.

The fix gives those cases a reference of the verify batch's width: the accepted prefix followed by a different tail
of the same length, rolled back by the same amount. The prefix rows are computed by the same kernels in both, so the
replay must match bit for bit, and a removed token that leaks into the kept state still shows, since the two removed
tails differ. `LLAMA_TEST_RS_EXACT_BAND=0` keeps the old narrow reference. The CI models are too small to show it.

## Packaging

- **Base**: `v20-c4b6890f8-r573` (fork tip `555cd5804`, PR repo `1d551c12`)
- **Target fold blocks**: `0013` (the drafter), `0005`/`0012` (replay rollback and recurrent state), `0000` (test)
- **Patches**: 0001 ngram-v2 (4 files, +399 -2), 0002 deep replay (10 files, +481 -55), 0003 and 0004 the test's
  reference at the 32- and 8-column kernel switches
- `git am --whitespace=error` on r573: clean, alone and together with `shared-pool-realloc-r573` and
  `dflash-cum-cut-r573`.

## Upstream delta `r571 -> r573`

Measured on `v20-c4b6890f8-r571` (fork tip `1d1f91b7e`); this patch code is identical on r573. `r572` and `r573`
folded #565, #569 and #566 (WDDM budget clamp, `--fit` MoE slab headroom, H2D stage ring-slot tail padding); of the
files these patches touch, only `src/llama-context.cpp` changed (the MoE transport buffer reserve, 512 to 2048 B),
outside the code paths here. The patches apply cleanly on r573 with `git am --whitespace=error`.

## Verification

Linux, ROCm 10.2, one RX 9070 (gfx1201, 16 GB), Ryzen 9 5900X. Qwen3.8 27B GSQ-RCO IQ3_S (with its MTP head),
`-c 8192 -ctk q8_0 -ctv q8_0`, greedy, 4 prompts of 286 to 629 tokens (code, mixed, edit, reasoning), 512 generated tokens each, one run per row;
`LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP=0` with ngram-mod.

Speed, t/s:

| Setup | mean | code | mixed | edit | reasoning |
|---|---|---|---|---|---|
| r571, MTP n3 + ngram-mod | 102.3 | 95.9 | 72.6 | 145.8 | 95.0 |
| r571 + this PR, MTP n3 + ngram-mod (switches unset) | 102.3 | 95.9 | 72.7 | 146.6 | 93.9 |
| r571 + this PR, MTP n3 + ngram-v2, `LLAMA_NGRAM_V2_REPLAY=1` | **110.4** | 93.6 | 72.0 | **182.0** | 94.2 |
| r571, ngram-mod alone | 46.4 | 38.5 | 38.6 | 69.9 | 38.5 |
| r571 + this PR, ngram-v2 alone, replay | **55.2** | 38.1 | 38.5 | **105.6** | 38.5 |

With the switches unset the greedy text is identical to r571 on all 4 prompts. With replay on, 3 of 4 prompts give
r571's text; the code prompt differs (see the last paragraph).

`test-recurrent-state-depth` on the same model (`-ngl 99 -c 512`):

| Run | r571 | r571 + this PR |
|---|---|---|
| default gate (n_rs_seq 1 to 15) | **FAIL: total failures = 64** (all at n_rs_seq 8 to 15, e.g. `n_rs_seq=8 rollback=1 max diff=0.176763`) | PASS: total failures = 0 |
| `LLAMA_TEST_RS_DEPTHS=63` (126 contexts) | | PASS: total failures = 0 |

On the dense 27B the gain is on repetitive output (the edit prompt) and prose is unchanged. On Qwen4-35B-A3B with
`-ncmoe 12` (measured on r555) the picture is mixed and we do not claim it: at MTP n2 ngram-v2 with replay wins
(+4 %), at n3 ngram-mod stays best and ngram-v2 with replay loses about 30 % at normal acceptance, probably long
drafts verified 64 rows wide with experts on the CPU. Not investigated yet.

With replay on, greedy text can change on a prompt where a verify wider than 32 rows flips a near-tie through the
BF16 paths above: the same class of difference as any verify wider than the decode kernels.

_Written with Claude Opus 5.5_
