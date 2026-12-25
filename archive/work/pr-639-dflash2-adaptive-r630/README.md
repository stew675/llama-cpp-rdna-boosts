# wip/dflash2-adaptive-3-7-r630

Opt-in adaptive draft depth (`3` or `7`) for probabilistic DFlash2 (`LLAMA_DFLASH2_ADAPTIVE=1`, default off).

- **Patch:** `patches/0001-speculative-adapt-sampled-DFlash2-blocks-to-recent-a.patch` (`+25 / -1` lines in `common/speculative.cpp`).
- **Base:** applies cleanly on `v20-9c6a37dab-r630` (`a97f1e7d2`).
- **Scope:** probabilistic DFlash2 only (`--spec-draft-sampling probabilistic`, `--spec-draft-n-max 7`, finite `temp > 0`). Does not apply to MTP or greedy DFlash2.

## How it works

Depth is chosen per sequence **before** sampling each block (never from the current block's draws), so rejection sampling remains unbiased:

- Resets `depth_score = 0` (depth `3`) in `begin()`.
- In `accept()`, ignores other drafters (e.g. `ngram-mod`), adds `+2` for `n >= 3`, `-1` for `n <= 1`, clamped to `[0, 6]`.
- `score < 3` drafts `3` tokens; `score >= 3` drafts `7`.

## Relation to PR #244

Narrower than closed PR #244 (`LLAMA_DFLASH_ADAPTIVE`, `261029.007`):

1. Only two verify widths (`3` and `7`) exist instead of stepping through `7 -> 6 -> 5 -> 4 -> 3 -> 4 -> 5 -> 6 -> 7`, with no cost model, timing state, or band-bound logic.
2. Targets sampled / probabilistic DFlash2 (`temp > 0`), starting at `3` so prose does not pay a downward transient while code/structured output promotes quickly to `7`.

## Measurements

Hardware: `RX 7900 GRE` + `RX 9070` (`split-mode = tensor`, `q8ce`, `q8_0` KV, `ubatch-size = 512`; ROCm `10.1` for the `r566`/`r579`/`r595` benches, `10.2` for the live `r604` run).
Model: Muse Glimmer 1.5 30B INT4 Q4_K + DFlash2 Q4_K, `spec-type = draft-dflash2,ngram-mod` (`n-match = 49`, `n-max = 16`), `temp = 1.0`, `top-k = 20`, `top-p = 0.95`, `min-p = 0`, `ctx-size = 500000`.

- **Baseline context (`r566`, `60:40`, 160 output tok, 3 seeds, no prefix reuse):**
  - Probabilistic DFlash2 gave +38% on sampled prose at depth 7 (**48.7 vs 35.3 t/s** greedy; Python **141.2 vs 141.4 t/s**). This patch stacks on top:
  - Fixed 7 (probabilistic): prose **48.7 t/s**, Python **141.2 t/s**
  - Fixed 3 (probabilistic): prose **55.8 t/s**, Python **108.8 t/s**
  - Native (no speculation): prose **45.6 t/s**, Python **45.7 t/s**
- **Adaptive `3/7` vs fixed `3` (`r579`, `60:40`, A/B/B/A, 240 output tok, no prefix reuse):**
  - Short Python decode: **137.2 vs 111.8 t/s (+22.7%)**
  - Long decode (26k-39k prompts): **79.6 vs 74.7 t/s (+6.6%)**
  - Long prefill: **1,230.5 vs 1,231.3 t/s**
- **Adaptive `3/7` vs native on 100k prose (`r595`, `50:50`, 5 pooled seeds):**
  - **45.92 vs 42.66 t/s (+7.6%)**, faster on 6/6 seeds (including fresh 128-token run).
- **Live service (`r604`, `50:50`, ~34 h, running local `=2` superset which skipped 0.26% of rounds):**
  - 1,294 tasks (>=16 output tokens), 557,931 generated tokens: **75.2 t/s weighted / 85.2 t/s median**
  - DFlash2: **47.7%** token acceptance (`379,191 / 795,087`), mean acceptance length **3.47-3.82**, ~8.0 ms/round draft time.

## Not yet measured / limits

- No fresh side-by-side adaptive `3/7` vs fixed `7` A/B/B/A at `temp = 1.0` on `50:50`, and no `GGML_CUDA_GRAPH_TRACE=1` multi-slot or `-ncmoe` arena trace yet.
- Guarded to `n_max == 7` as tested.
