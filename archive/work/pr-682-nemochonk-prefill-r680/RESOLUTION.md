# PR #682 resolution — NemoChonk prefill series (r684, 2026-12-28)

**Outcome:** accepted and integrated into existing layer blocks `0000`, `0001`, `0004`, `0007`, `0012` and `0016`
(no block added, renumbered or retired; no CLI option, env var, `#define` or default added beyond the contributor's
switches and the delivery diagnostic).  The PR branch was merged into `main` (`d3f5a02b`) for the formal
merged-PR acknowledgement, then its seven patches were adapted and folded, and the submission directory moved whole
here (no stub).

## What the PR proposed

Seven patches on r680/r681 for NemoChonk prefill and long-context memory, with `GGML_CUDA_TOP_K_FILTER`,
`LLAMA_NC_TP_ATTN`, `LLAMA_NC_TP_INDEXER` and the existing `GGML_CUDA_LIGHTNING_INDEXER4_Q8` switches:

| patch | what it does | output |
|---|---|---|
| 0001 | top-k over long rows samples a threshold, reads each row once to gather candidates, selects exactly (radix fallback) | same set |
| 0002 | dense lightning indexer takes cell positions / visible ranges; no packed kq mask in prefill (RDNA4) | same bits |
| 0003 | sparse attention lists built from a shared-memory bitmap (<= 262144 cells; pool-scratch byte plane deeper) | same bits |
| 0004 | sparse tile kernel runs at 8+ heads/KV head with Q8_0 cache on RDNA4 | rounding |
| 0005 | `-sm tensor` splits the 16 query heads over devices, K/V and caches mirrored | rounding |
| 0006 | `-sm tensor`: each device scores its own indexer tokens in <= 512-token slices | same lists |
| 0007 | Q8_0 indexer keys use the WMMA kernel in prefill where the dense indexer scores in slices | rounding |

The contributor's Nano UD-Q4_K_XL 2x R9700 (`-sm tensor -c 262144 -np 4 -kvu`, MTP n-max 3) measurements:
Q8_0 `-ub 1024` prefill 4162/3036/2238 -> 4842/4593/4323 t/s at 31K/130K/253K, decode 23.33 -> 21.84 ms/step,
VRAM peak 32236 -> 30671 MiB; F16 `-ub 1024` prefill 3626/2777/2240 -> 4891/4664/4413; `TOP_K` 534/534,
`LIGHTNING_INDEXER` 374/374, `FLASH_ATTN_EXT` 8167/8167, tkh 637/637, fah 36/36.

## Fold placement and delivery polish

* Block `0000`: `ggml-ext.h`, `ggml.c`, `ggml-backend-meta.cpp` (derived-mask op params + `TOKEN_SCATTER` split
  state).  Block `0001`: `ggml-cpu.cpp` (CPU derived mask).
* Block `0004`: `fattn-common.cuh` + `fattn.cu` bitmap sparse-list kernel hunks.
* Block `0007`: `top-k.cu` filtered long-row selection.
* Block `0012`: `fattn.cu` STEP 1B comment, `lightning-indexer.cu`, `llama-kv-region.cpp`, `llama-model.cpp`,
  `src/models/nemochonk.cpp` (derived-mask prefill indexer, token slices, Q8_0 WMMA prefill indexer, query-head
  tensor split, census).
* Block `0016`: `fattn.cu` `gqa_min` hunk (`n_q_band` is block-0016-owned).  The 8-head threshold is gated on
  `GGML_CUDA_FA_TILE_Q8_SPARSE` so `=0` restores both the pre-r680 decode route and the pre-r684 12-head dispatch.
* Added diagnostic `LLAMA_NC_TP_CENSUS=1` (`-lv 4`): once-per-model `NemoChonk tensor-split attention:
  nc_attn_split=<0|1> tp_attn=<0|1>` (keyed by model pointer so `--fit`'s log scope does not swallow it) and
  per-shape `NemoChonk indexer prefill: derived=1 tokens=<T> devs=<N> split=<0|1> rows_max=<N> parts=<N>`; absent
  under `LLAMA_NEMOCHONK_DERIVED_MASK=0` / `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0`.
* `llama-kv-region.cpp` window warning names NemoChonk with `LLAMA_NC_TP_ATTN`.

## Assessment / validation

Functional claims reproduce.  Numeric rows (`scripts/numeric-defaults.tsv`, `GREEDY-PURITY.md` §140):

* **exact** — `r684-topk-filter` (ctx 16384 q8_0 1 GPU vs `GGML_CUDA_TOP_K_FILTER=0`: 0.000000 / 100.000 %, base
  PPL 3.6965; tkh 637/637 gfx1201/gfx1100/gfx1151); `r684-derived-mask-tp-indexer` (ctx 8192 2-GPU tensor F16 vs
  `LLAMA_NEMOCHONK_DERIVED_MASK=0`: -0.000000 / 100.000 %, base PPL 6.5271; ctx 2048 vs derived=0 and vs
  `LLAMA_NC_TP_INDEXER=0`: 0.000000 / 100.000 %, base PPL 5.1456); `r684-sparse-list-bitmap` (`fah` harness 36/36
  output hashes equal r680/r683 on gfx1201, clean on gfx1100/gfx1151).
* **family-switch** (§46 same-kernel control) — `r684-q8-wmma-indexer-prefill` (ctx 8192 1 GPU q8_0 ub1024/control
  512 vs `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0`: 0.001197 / 98.095 %, base 6.5224 / control 6.5214, control 0.001337 /
  97.851 %); `r684-nc-tp-attn` (ctx 8192 2-GPU tensor q8_0 ub1024/control 512 vs `LLAMA_NC_TP_ATTN=0`: 0.001271 /
  98.120 %, base 6.5264 / control 6.5201, control 0.001236 / 98.120 %); `r684-q8-sparse-tile-gqa8` (ctx 3072 2-GPU
  tensor q8_0 ub8/control 4 vs `GGML_CUDA_FA_TILE_Q8_SPARSE=0`: 0.001019 / 98.502 %, base 7.1434 / control 7.1471,
  control 0.001592 / 97.329 %; a ctx 4096 arm read 97.460 % against a 97.362 % control and was not used).

Gate 93 (`scripts/gate-nemochonk-prefill.sh`) covers the `LLAMA_NC_TP_CENSUS` arms (2-GPU default
`nc_attn_split=1 tp_attn=1` and `derived=1 tokens=64 devs=2 split=1`, `LLAMA_NC_TP_ATTN=0` `nc_attn_split=0
tp_attn=0`, `LLAMA_NC_TP_INDEXER=0` `devs=1 split=0`, 1-GPU `derived=1 ... devs=1 split=0`, absence under
derived_mask=0 and Q8=0), all seven KLD comparisons (tight limits for exact, default limits with controls for
family-switches) and the GPU journal.  Release `v20-96585a55b-r684` derived tree
`f4c5770791f208be505f9009efb1f0f67ad87397` / tip `dc4e2bfc4`; full release-tree validation, cross-arch builds
(gfx1100 `fingon`, gfx1151 `halo`) and gate evidence are recorded in `WORKLOG.md` 261228.016/017 and `INVARIANTS.md`
r684.

**Records.**  `WORKLOG.md` 261228.016/017, `INVARIANTS.md` r684, `GREEDY-PURITY.md` §140, `DIAGNOSTIC.md` /
`ENVIRONMENT.md` §75 (extended §73), `patches/README.md` 261228.016, `CONTRIBUTORS.md` PR #682, `MANIFESTS.md` gate
93, `benchmarks/2026-12-28-pr682-nemochonk-prefill.md`, `wip/CAMPAIGNS.md` archive entry.
