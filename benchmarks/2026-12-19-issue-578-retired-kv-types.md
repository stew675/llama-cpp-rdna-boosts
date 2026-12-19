# Issue #578: retired q4_1/q5_0 K/V types do not come back by default

Date: 2026-12-19. Box: Ryzen 9950X3D, 3 x R9700 (gfx1201, 32 GiB each), ROCm 10.2.0
(`/opt/rocm-10.2.0-gfx120X`).  Model: `Muse-Glimmer-1.5-30B-Q8_0.gguf` (27.57 GiB, 27.85 B, 52 layers;
13 global attention layers and 39 SWA-2048 layers, head 256 / 2 K/V heads).  Build: local
`~/llama.cpp` at the r577 candidate tree with the **default seven-pair** `GGML_CUDA_FA_QUANTS`
(`q4_0-q4_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3`).

## What the report asked

Issue #578 asked for the native `q4_1-q4_1` FA vector pair back and in the default
`GGML_CUDA_FA_QUANTS` list, because the reporter's Muse Glimmer recipe suggestion places `q4_1` on the
13 global layers and `f16` on the 39 SWA layers once upstream PR #35154's per-cache-type SWA flags land.
That PR is still open and unmerged; this delivery has no `--cache-type-k-swa` / `--cache-type-v-swa`
surface, and a model recipe is a suggestion, not a requirement.  Nothing forces `q4_1` or `q5_0`.

## Why the retirement stands

The r433 measurement (`benchmarks/2026-12-05-kv-type-size-speed-quality.md`) already ranked the two
retired types below their neighbours on both axes the reporter cares about:

| type | block bytes / QK | bits/weight | KV per token (27B geometry) | mean KLD @ 16k depth | same-top-p @ 16k |
|---|---:|---:|---:|---:|---:|
| `iq4_nl` | 18 / 32 | 4.5 | 73.1 KB | **0.007427** | 97.46 % |
| `q4_1` | 20 / 32 | 5.0 | 81.3 KB | 0.009983 | 97.44 % |
| `q5_0` | 22 / 32 | 5.5 | 89.4 KB | 0.005957 | 98.32 % |
| `q5_1` | 24 / 32 | 6.0 | 97.5 KB | **0.002779** | 98.45 % |

`iq4_nl` carries 10 % less KV than `q4_1` for a 34 % lower mean KLD at 16k depth; `q5_1` beats `q5_0`
on size, quality and decode.  Both replacements are already native and in the default pair set.
Since r443 `q4_1` and `q5_0` are retired outright: their instance TUs were deleted and naming either in
`GGML_CUDA_FA_QUANTS` is a configure error.  A `-ctk q4_1` / `-ctv q5_0` cache still runs on the
F16-staging path with the existing warning.

## Muse Glimmer reproduction (gfx1201, 3 devices `-sm tensor`)

`llama-bench -p 0 -n 32 -d 0,32768,65536 -r 2 -t 8 -fa on -ngl 99 -sm tensor -mg 0 -ctk <T> -ctv <T>`:

| KV type | native / staged | tg32 d0 | tg32 d32768 | tg32 d65536 |
|---|---|---:|---:|---:|
| `q4_1` | staged (F16 fallback) | 38.39 ± 0.11 | 35.80 ± 0.35 | 34.64 ± 0.20 |
| `iq4_nl` | native | 38.42 ± 0.14 | 36.38 ± 0.47 | **35.59 ± 0.22** |
| `q5_1` | native | 39.01 ± 0.13 | 36.62 ± 0.26 | 36.00 ± 0.13 |
| `q8_0` | native | 39.69 ± 0.13 | 37.43 ± 0.13 | 36.71 ± 0.13 |

`iq4_nl` is already faster than staged `q4_1` at depth on the model in the issue, with a smaller cache
and lower KLD.  The same run printed the pre-r577 fallback line telling the user to add `q4_1-q4_1` to
`GGML_CUDA_FA_QUANTS`, which has been impossible since r443.  r577 fixes that warning (in all three
FA families) to say the types are retired and to name `iq4_nl` / `q5_1` instead; the non-retired
missing-pair message still names `GGML_CUDA_FA_QUANTS`.

## Decision

Do not restore `q4_1` or `q5_0`, and do not add them back to the default.  Keep the seven-pair default.
Document that `iq4_nl` replaces `q4_1` and `q5_1` replaces `q5_0`, and correct the stale current-state
docs that still claimed the retired pairs could be restored with `-DGGML_CUDA_FA_QUANTS=...`.

Operational note: the local `~/bin/build-llama-rocm` had its active default left at the four-pair arm
(`q8_0-q5_1;q8_0-q8_0;bf16-bf16;f16-f16`), so its cached `build-rocm` staged `iq4_nl` too.  Restored the
active default to the documented seven pairs before these measurements and release gates.
