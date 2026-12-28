# PR #682 — NemoChonk prefill series on RDNA4 (r684, 2026-12-28)

**`WORKLOG.md` 261228.016**, **`INVARIANTS.md` r684**, **`GREEDY-PURITY.md` §140**, **`DIAGNOSTIC.md` /
`ENVIRONMENT.md` §75**, **`patches/README.md` 261228.016**, **gate 93
`scripts/gate-nemochonk-prefill.sh`**.

Contributor PR #682 (`@briansp2020`, `register`) ships seven patches on r680/r681 for NemoChonk prefill and
long-context memory.  Accepted as-is functionally and folded into existing layer blocks — no block added,
renumbered or retired; no new CLI option or default.  The submission is archived whole at
`archive/work/pr-682-nemochonk-prefill-r680/` with `RESOLUTION.md`.

## What the seven patches do, and where each landed

| PR patch | what it does | output | block |
|---|---|---|---|
| 0001 | Top-k over long rows (>= 16384 columns) samples 4096 columns for a threshold, reads each row once to gather candidates (cap 8192), then selects exactly; a bad sample falls back to the 5-pass radix path (`GGML_CUDA_TOP_K_FILTER`). | same set, **exact** | `0007` (`top-k.cu`) |
| 0002 | Dense lightning indexer takes cell positions and visible ranges (no packed `[n_kv, T]` kq mask in prefill) on RDNA4 (`LLAMA_NEMOCHONK_DERIVED_MASK`, also gates 0006 and the prefill half of 0007). | same bits, **exact** | `0000` (`ggml-ext.h`, `ggml.c`, `ggml-backend-meta.cpp`), `0001` (`ggml-cpu.cpp`), `0004` (`fattn-common.cuh`, `fattn.cu`), `0012` (`nemochonk.cpp`, `lightning-indexer.cu`) |
| 0003 | Sparse attention union lists built from a shared-memory bitmap up to 262144 cells (40 KiB; deeper contexts use a pool-scratch byte plane), preserving the dense/1A accumulation order. | same bits, **exact** (no switch) | `0004` (`fattn-common.cuh`, `fattn.cu`) |
| 0004 | Sparse tile kernel runs at 8+ heads per KV head on RDNA4 Q8_0 (`gqa_min` 12 -> 8 when `K->ne[3] == 1`, gated on `GGML_CUDA_FA_TILE_Q8_SPARSE` so `=0` restores the pre-0004 dispatch). | rounding, **family-switch** | `0016` (`fattn.cu`, `n_q_band` owner) |
| 0005 | `-sm tensor` splits the 16 query heads over devices with K/V and their caches mirrored, in groups of 8 (`LLAMA_NC_TP_ATTN=0` keeps a layer on one device). | rounding, **family-switch** | `0012` (`llama-model.cpp`, `nemochonk.cpp`) |
| 0006 | `-sm tensor`: each device scores its own indexer tokens in slices of at most 512 tokens (`LLAMA_NC_TP_INDEXER=0` = every device scores all tokens); score matrix stays <= 0.5 GiB/device at 262144 cells / 2048 tokens. | same lists, **exact** | `0012` (`nemochonk.cpp`, `ggml-backend-meta.cpp` split state in `0000`) |
| 0007 | Q8_0 indexer keys use the WMMA kernel in prefill too where the dense derived-mask indexer scores in slices (`GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` restores filtered/generic). | rounding, **family-switch** | `0012` (`nemochonk.cpp`, `lightning-indexer.cu`) |

Delivery polish beyond the patches: the 8-head `gqa_min` is behind `GGML_CUDA_FA_TILE_Q8_SPARSE` (block `0016`),
a new `LLAMA_NC_TP_CENSUS=1` diagnostic prints the model-keyed attention split line and per-shape derived prefill
indexer line (`-lv 4`), and the `llama-kv-region.cpp` window warning names NemoChonk with `LLAMA_NC_TP_ATTN`.

## Contributor performance table (Nano UD-Q4_K_XL, 2x R9700, `-sm tensor -c 262144 -np 4 -kvu`, MTP n-max 3)

| KV, ubatch | build | prefill t/s 31K / 130K / 253K | decode ms/step @253K | VRAM peak MiB |
|---|---|---|---|---|
| Q8_0, 1024 | r680 | 4162 / 3036 / 2238 | 23.33 | 32236 |
| | patched | 4842 / 4593 / 4323 | 21.84 | 30671 |
| Q8_0, 2048 | r680 | 4470 / 3213 / 2361 | 23.34 | 32562 |
| | patched | 5336 / 5094 / 4797 | 21.93 | 30993 |
| F16, 1024 | r680 | 3626 / 2777 / 2240 | 23.67 | 32551 |
| | patched | 4891 / 4664 / 4413 | 22.28 | 31473 |

All access codes placed in each prompt were found in every run, 0 GPU faults.  The PR's Qwen3.8-Flash-Next
UD-IQ4_XS (`--n-cpu-moe 30 -ub 4096`) rerun read the same greedy text and ran at the same rate (2743-2800 vs
2787-2819 t/s), and its 2x R9700 `-ub 2048` 262144-context OOM at r680 was fixed by the sliced scoring.

## Delivery reproduction of the headline speed-up (gfx1201 `soar`, 2x R9700 devices 0,2, 2026-12-28)

Measured on the shipped r683 and r684 binaries (`build-r683` at `12ec5d1cd` vs `build-rocm` at `2b8baa674`/tree
`f4c57707`): Nano UD-Q4_K_XL, Q8_0 K/V, `-ngl 99 -sm tensor -mg 0 -fa on -b 4096 -ub <ub> -c <ctx>`, pinned
`MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`, `llama-cli` with `prompts/prompt-32768.txt` (~32.8K),
`prompt-131072.txt` (~131.1K) and `prompt-261000.txt` (~261K), `-n 32`, one run per arm.  These prompts are the
nearest available files to the PR's 31K/130K/253K; the shape is the same all-VRAM split.

| KV, ubatch | prompt | r683 prefill t/s | r684 prefill t/s | delta | r683 gen t/s | r684 gen t/s |
|---|---|---:|---:|---:|---:|---:|
| Q8_0, 1024 | ~32K | 4277.6 | 4888.9 | **+14.3 %** | 68.4 | 71.5 |
| Q8_0, 1024 | ~131K | 3145.9 | 4704.0 | **+49.5 %** | 67.9 | 68.2 |
| Q8_0, 1024 | ~261K | 2255.4 | 4464.5 | **+97.9 %** | 62.8 | 64.7 |
| Q8_0, 2048 | ~261K | 2448.6 | 5109.7 | **+108.7 %** | 62.3 | 64.5 |

The direction and magnitude match the PR's headline table (Q8_0 ub 1024: 4162/3036/2238 -> 4842/4593/4323 t/s
at 31K/130K/253K; ub 2048 at 253K: 2361 -> 4797 t/s).  Decode here is plain greedy `llama-cli` generation (32
tokens), not the PR's MTP-3 server ms/step, so it is only a sanity check: it is flat-to-slightly-up, not the headline.
No VRAM peak was recorded in this quick reproduction.

## Delivery KLD points (gfx1201, ROCm 10.2, Nano UD-Q4_K_XL, pinned `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`)

Base files under `~/.cache/rdna-boosts/gates/pr682/`; measured against the switch arm named in each base meta.

| PR patch / mechanism | point | switch arm (base) | base / control PPL | mean KLD | same top p | limit |
|---|---|---|---|---:|---:|---|
| 0001 top-k filter | ctx 16384 ch1 1 GPU q8_0 `-ncmoe 40 -lme mirror` | `GGML_CUDA_TOP_K_FILTER=0` | 3.6965 / same | **0.000000** | **100.000 %** | exact (<= 0.000001 / 99.99 %) |
| 0002/0006 derived mask + token slices | ctx 8192 ch1 2 GPU tensor F16 `-ncmoe 40 -lme mirror` | `LLAMA_NEMOCHONK_DERIVED_MASK=0` | 6.5271 / same | **-0.000000** | **100.000 %** | exact |
| 0002/0006 derived mask (ctx 2048) | ctx 2048 ch1 2 GPU tensor F16 | `LLAMA_NEMOCHONK_DERIVED_MASK=0` | 5.1456 / same | **0.000000** | **100.000 %** | exact |
| 0006 indexer token slices | ctx 2048 ch1 2 GPU tensor F16 | `LLAMA_NC_TP_INDEXER=0` | 5.1456 / same | **0.000000** | **100.000 %** | exact |
| 0007 prefill Q8_0 WMMA indexer | ctx 8192 ch1 `-ub 1024` 1 GPU q8_0 | `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` | 6.5224 / 6.5214 | 0.001197 | 98.095 % | family-switch (control 0.001337 / 97.851 %) |
| 0005 query-head tensor split | ctx 8192 ch1 `-ub 1024` 2 GPU tensor q8_0 | `LLAMA_NC_TP_ATTN=0` | 6.5264 / 6.5201 | 0.001271 | 98.120 % | family-switch (control 0.001236 / 98.120 %) |
| 0004 sparse-tile 8-head threshold | ctx 3072 ch1 `-ub 8` 2 GPU tensor q8_0 | `GGML_CUDA_FA_TILE_Q8_SPARSE=0` | 7.1434 / 7.1471 | 0.001019 | 98.502 % | family-switch (control 0.001592 / 97.329 %) |

The ctx 4096 arm of 0004 read 97.460 % same-top-p against a 97.362 % same-kernel control (both outside the
absolute floor); ctx 3072 is the register row because it clears the absolute limits.  The 0003 bitmap builds
the same lists in the same order, so its oracle is the `fah` sparse-lists harness: **36/36 identical output
hashes** against r680/r683 on gfx1201 (`archive/work/pr-682-nemochonk-prefill-r680/logs/sparse-lists.txt`).

## Gate 93 (`scripts/gate-nemochonk-prefill.sh`) and validation

Gate 93 checks the `LLAMA_NC_TP_CENSUS` arms and all seven KLD comparisons above, plus a clean GPU journal:
2-GPU `-sm tensor` default logs `nc_attn_split=1 tp_attn=1` and `derived=1 tokens=64 devs=2 split=1`;
`LLAMA_NC_TP_ATTN=0` logs `nc_attn_split=0 tp_attn=0`; `LLAMA_NC_TP_INDEXER=0` logs `devs=1 split=0`; 1-GPU
default logs `derived=1 ... devs=1 split=0`; `LLAMA_NEMOCHONK_DERIVED_MASK=0` and
`GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` log no derived prefill indexer census.  Companion validation: `test-backend-ops`
`TOP_K` 534/534 and `LIGHTNING_INDEXER` 374/374, `tkh` 637/637 on gfx1201/gfx1100/gfx1151, `fah` 36/36 hashes on
gfx1201 and clean on gfx1100/gfx1151; whole-set build rc 0; `gate-nemochonk-tensor-split.sh` and
`gate-nemochonk-decode.sh` PASS on the tree; release-tree validation recorded in `WORKLOG.md` 261228.016/017.

## Records

`scripts/numeric-defaults.tsv` rows `r684-topk-filter`, `r684-sparse-list-bitmap`,
`r684-derived-mask-tp-indexer`, `r684-nc-tp-attn`, `r684-q8-wmma-indexer-prefill`, `r684-q8-sparse-tile-gqa8`;
`INVARIANTS.md` r684; `GREEDY-PURITY.md` §140; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §75; `patches/README.md`
261228.016; `CONTRIBUTORS.md` PR #682; `MANIFESTS.md` gate 93 row; `WORKLOG.md` 261228.016; archive
`archive/work/pr-682-nemochonk-prefill-r680/` (`RESOLUTION.md`).
