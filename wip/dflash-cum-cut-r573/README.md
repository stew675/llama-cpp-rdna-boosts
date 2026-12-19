# speculative: DFlash drafts stop where the chain's cumulative probability falls below a threshold (r573)

`--spec-draft-p-min` stops a draft at the first token whose own top probability is low. These two switches stop it
where the product of the top probabilities along the draft falls below p, which is the drafter's own estimate of
the chance that the whole draft is accepted. Both are off by default.

| Switch | Drafter | Default |
|---|---|---|
| `LLAMA_DFLASH_P_CUM=p` | `draft-dflash` | 0 (off) |
| `LLAMA_DFLASH2_P_CUM=p` | `draft-dflash2` | 0 (off) |

Greedy only: the probabilities are the draft sampler's.

## Why

A block-16 drafter (z-lab's Qwen3.6-35B-A3B DFlash) verifies long, low-confidence tails at `--spec-draft-n-max 15`
and loses to `n_max 7`. The cut keeps deep drafts while the chain is likely and stops them when it is not; most of the
gain is on mixed prose and code, where long drafts are mostly rejected. The threshold matters little between 0.25
and 0.5.

## Fix

Multiply the draft sampler's top probabilities along the block and stop below p (`common/speculative.cpp`, +14 for
DFlash, +18 for DFlash2). With the switch unset the draft loop is unchanged.

## Packaging

- **Base**: `v20-c4b6890f8-r573` (fork tip `555cd5804`, PR repo `1d551c12`)
- **Target fold block**: `0013` (the draft family)
- **Patches**: `0001-speculative-plain-DFlash-drafts-stop-where-the-chain.patch` (+14),
  `0002-speculative-DFlash2-drafts-stop-where-the-chain-s-cu.patch` (+18), `common/speculative.cpp` only
- `git am --whitespace=error` on r573: clean, alone and together with `shared-pool-realloc-r573` and
  `ngram-v2-replay-r573`.
- `n_max` above 8 with a cut needs `shared-pool-realloc-r573`: a cut draft is a short verify, which triggers that
  crash on r571 by itself.

## Upstream delta `r571 -> r573`

Measured on `v20-c4b6890f8-r571` (fork tip `1d1f91b7e`); this patch code is identical on r573. `r572` and `r573`
folded #565, #569 and #566 (WDDM budget clamp, `--fit` MoE slab headroom, H2D stage ring-slot tail padding), none
of which touches the files of this PR. The patches apply cleanly on r573 with `git am --whitespace=error`.

## Verification

Linux, ROCm 10.2, one RX 9070 (gfx1201, 16 GB), Ryzen 9 5900X. Qwen3.6-35B-A3B UD-Q4_K_M with z-lab DFlash Q4_K_M,
`-ncmoe 21 -c 131072 -ctk q8_0 -ctv q8_0`, greedy, 4 prompts of 286 to 629 tokens (code, mixed, edit, reasoning), 512
generated tokens each, one run per row, t/s.

| Setup | mean | code | mixed | edit | reasoning | draft acceptance |
|---|---|---|---|---|---|---|
| r571, `--spec-draft-n-max 7` | 74.7 | 85.4 | 43.4 | 91.0 | 78.8 | 0.45 |
| r571 + this patch, switch unset | 75.7 | 85.7 | 43.1 | 94.2 | 79.6 | 0.45 |
| r571 + this patch, `LLAMA_DFLASH_P_CUM=0.25` | **88.9** | 94.7 | 65.7 | 104.5 | 90.9 | 0.78 |

+17 % over the same setting without the cut, most of it on the mixed prompt (+52 %), where long drafts are mostly
rejected. With the switch unset the greedy text is identical to r571 on all 4 prompts. On r555 the same comparison
gave 87.9 against 102.5 (+16.6 %), and 0.35 / 0.5 gave 100.4 / 101.0, so the threshold matters little in that range.

DFlash2 on Qwen3.8 27B gains less (+1.9 % at 0.3, measured on r555); it is included because it costs nothing when off
and the code is the same shape as the DFlash one.

Greedy text: on Qwen3.6 any change of verify width changes the greedy text (n_max 7 against 15 with no cut already
differs on all 4 prompts), so the cut does too; with the switch unset the text is identical to r571.

_Written with Claude Opus 5.5_
