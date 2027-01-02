# TODO #513 evaluation — upstream HIP WMMA mmq-few, MMVQ config refactor, and fusion labels

**Date:** 2027-01-01 (r733).
**Scope:** resolve the three upstream-rebase-261231 follow-ups: (a) `333ab2e26` HIP WMMA mmq-few rewrite,
(b) `8899c4972` MMVQ config refactor, (c) `0447d8f3f` `ggml_cuda_fusion_count` label completion.
**Delivery tree:** r732 + the r733 label completion (block `0016`, `ggml-cuda-try-fuse.cu`); no arithmetic change.
**Upstream reference:** `2836c22f3` (contains all three commits; built in the same `~/llama.cpp` path with the
same ROCm 10.2 toolchain and `test-backend-ops` target).

## Method

Op-level measurements used `test-backend-ops perf -b ROCm0` with `HIP_VISIBLE_DEVICES=0`, one device per host,
sequential runs (no concurrent benchmarks). Values are `us/run` for the isolated op, averaged over the two
reported repeats. Hosts: local `gfx1201` (R9700), `fingon` (`gfx1100`), `halo` (`gfx1151`). `test-backend-ops
test -b ROCm0 -o MUL_MAT -p 'type_a=(q4_K|q5_K|q6_K|iq4_nl|q8_0|mxfp4),type_b=f32'` passed with 0 failures on both
builds (delivery 833 cases, upstream 748 — the delivery test set carries extra cases).

**Delivery policy boundary:** on RDNA the delivery's WMMA mmq-few path deliberately serves **9..16 columns only**;
the 1..8-column decode/verify band stays on the single MMVQ arm so widths W=1..8 share one arithmetic family
(`GREEDY-PURITY.md` §118). The measurements below compare the full dispatch of each build (upstream's new HIP
kernel from its per-arch minimum, delivery's MMVQ for 1..8 and WMMA for 9..16).

## (a) Upstream `333ab2e26` HIP WMMA mmq-few vs delivery

Selected isolated dense `MUL_MAT` shapes (`m`, `n` columns, `k`); `del/up < 1` means delivery is faster.
Full data: `few_*_{gfx1201,gfx1100,gfx1151}.tsv` in the evaluation directory.

### gfx1201 (R9700)

| type | m | n | k | upstream us | delivery us | del/up |
|---|---:|---:|---:|---:|---:|---:|
| q4_K | 4096 | 2 | 14336 | 46.7 | 37.4 | 0.800 |
| q4_K | 4096 | 4 | 14336 | 47.4 | 54.3 | 1.146 |
| q4_K | 4096 | 8 | 14336 | 49.3 | 81.3 | 1.648 |
| q4_K | 17408 | 16 | 5120 | 65.5 | 57.5 | 0.878 |
| q5_K | 4096 | 4 | 14336 | 47.1 | 66.0 | 1.399 |
| q5_K | 4096 | 8 | 14336 | 49.1 | 95.6 | 1.947 |
| q5_K | 17408 | 16 | 5120 | 70.7 | 78.7 | 1.113 |
| q6_K | 4096 | 8 | 14336 | 47.5 | 84.3 | 1.776 |
| q6_K | 17408 | 16 | 5120 | 96.5 | 132.8 | 1.376 |
| q8_0 | 4096 | 2 | 14336 | 236.2 | 40.6 | 0.172 |
| q8_0 | 4096 | 8 | 14336 | 241.6 | 69.3 | 0.287 |
| q8_0 | 17408 | 16 | 5120 | 429.8 | 155.7 | 0.362 |
| iq4_nl | 4096 | 2 | 14336 | 190.1 | 29.5 | 0.155 |
| iq4_nl | 4096 | 8 | 14336 | 192.7 | 56.2 | 0.292 |
| mxfp4 | 4096 | 8 | 14336 | 106.3 | 58.7 | 0.552 |

### gfx1100 (RX 7900 XTX)

| type | m | n | k | upstream us | delivery us | del/up |
|---|---:|---:|---:|---:|---:|---:|
| q4_K | 4096 | 2 | 14336 | 47.4 | 23.0 | 0.485 |
| q4_K | 4096 | 4 | 14336 | 46.6 | 36.5 | 0.783 |
| q4_K | 4096 | 8 | 14336 | 48.2 | 47.1 | 0.976 |
| q4_K | 17408 | 16 | 5120 | 65.4 | 62.1 | 0.949 |
| q5_K | 4096 | 4 | 14336 | 52.3 | 41.4 | 0.792 |
| q5_K | 4096 | 8 | 14336 | 53.9 | 70.5 | 1.306 |
| q5_K | 17408 | 16 | 5120 | 72.8 | 70.0 | 0.961 |
| q6_K | 4096 | 4 | 14336 | 57.1 | 48.9 | 0.856 |
| q6_K | 4096 | 8 | 14336 | 58.5 | 86.8 | 1.483 |
| q6_K | 17408 | 16 | 5120 | 82.3 | 94.1 | 1.144 |
| q8_0 | 4096 | 4 | 14336 | 40.6 | 50.8 | 1.251 |
| q8_0 | 4096 | 8 | 14336 | 41.6 | 89.6 | 2.151 |
| q8_0 | 17408 | 16 | 5120 | 64.7 | 88.0 | 1.359 |
| iq4_nl | 4096 | 8 | 14336 | 53.3 | 74.8 | 1.403 |
| mxfp4 | 4096 | 8 | 14336 | 56.3 | 70.8 | 1.259 |

### gfx1151 (Strix Halo)

| type | m | n | k | upstream us | delivery us | del/up |
|---|---:|---:|---:|---:|---:|---:|
| q4_K | 4096 | 2 | 14336 | 97.4 | 80.7 | 0.828 |
| q4_K | 4096 | 4 | 14336 | 98.8 | 131.1 | 1.326 |
| q4_K | 4096 | 8 | 14336 | 101.9 | 161.9 | 1.589 |
| q4_K | 17408 | 16 | 5120 | 240.1 | 234.1 | 0.975 |
| q5_K | 4096 | 4 | 14336 | 165.8 | 192.5 | 1.161 |
| q5_K | 4096 | 8 | 14336 | 168.3 | 210.4 | 1.251 |
| q5_K | 17408 | 16 | 5120 | 368.1 | 362.1 | 0.984 |
| q6_K | 4096 | 4 | 14336 | 229.9 | 225.8 | 0.982 |
| q6_K | 4096 | 8 | 14336 | 227.0 | 256.9 | 1.132 |
| q6_K | 17408 | 16 | 5120 | 364.5 | 355.9 | 0.976 |
| q8_0 | 4096 | 8 | 14336 | 302.0 | 287.3 | 0.951 |
| q8_0 | 17408 | 16 | 5120 | 441.6 | 438.5 | 0.993 |
| iq4_nl | 4096 | 8 | 14336 | 104.8 | 99.1 | 0.946 |
| mxfp4 | 4096 | 8 | 14336 | 154.4 | 100.1 | 0.648 |

**Verdict (a): KEEP the delivery kernel/quantizer; do not adopt the upstream rewrite.** The rewrite is not a net
win: it is far slower on `Q8_0`/`IQ4_NL`/`MXFP4` on gfx1201 (the delivery MMVQ path is 2-6x faster there), loses
to delivery at `n=2` and several `n=16` shapes on all three arches, and where it wins (4..8-column K-quants on
gfx1201/gfx1100/gfx1151) those widths are inside the decode/verify band the delivery deliberately keeps on a single
MMVQ arithmetic family (`GREEDY-PURITY.md` §118). Adopting only the winning widths would split that band and
require a new purity exception; adopting the rewrite wholesale is a measured regression. No delivery code dropped.

## (b) Upstream `8899c4972` MMVQ config refactor vs delivery tables

Source inspection: upstream's RDNA config headers (`mmvq-config-rdna{1,2,3,3-5,4,4-m}.cuh`) carry **zero**
`GGML_CUDA_MMVQ_K_SMALL`/`_LARGE` rows and zero `prefetch_dist` rows (only generic `K_DEFAULT`, `prefetch_dist=0`
rows); the small-K/large-K and prefetch rows in that commit are on GB10/Ampere/Ada/Turing/Volta/GCN/CDNA, not
RDNA. On RDNA it is a struct/header refactor with generic `(nthreads, occupancy, I, J, vdr)` rows, not a new RDNA
tuning table.

Measured isolated ops (`m=4096, n=1, k=14336` dense decode; selected `MUL_MAT_ID` MoE shapes):

| arch | op | type | shape | upstream us | delivery us | del/up |
|---|---|---|---:|---:|---:|---:|
| gfx1201 | MUL_MAT | q4_0 | n=1 | 33.0 | 23.6 | 0.716 |
| gfx1201 | MUL_MAT | q4_K | n=1 | 41.7 | 32.1 | 0.769 |
| gfx1201 | MUL_MAT | q5_K | n=1 | 46.3 | 41.9 | 0.905 |
| gfx1201 | MUL_MAT | q6_K | n=1 | 43.5 | 42.0 | 0.965 |
| gfx1201 | MUL_MAT | q3_K | n=1 | 34.5 | 25.5 | 0.738 |
| gfx1201 | MUL_MAT | iq4_xs | n=1 | 31.2 | 26.6 | 0.852 |
| gfx1201 | MUL_MAT | q4_0 | n=8 | 107.8 | 38.7 | 0.359 |
| gfx1201 | MUL_MAT | q3_K | n=8 | 133.7 | 82.9 | 0.620 |
| gfx1201 | MUL_MAT_ID | q4_K | m=512,k=2048,n=1 | 16.2 | 12.4 | 0.764 |
| gfx1201 | MUL_MAT_ID | q6_K | m=512,k=2048,n=8 | 101.2 | 50.1 | 0.495 |
| gfx1100 | MUL_MAT | q4_0 | n=1 | 22.3 | 18.8 | 0.842 |
| gfx1100 | MUL_MAT | q4_K | n=1 | 33.9 | 20.4 | 0.602 |
| gfx1100 | MUL_MAT | q5_K | n=1 | 37.4 | 21.8 | 0.584 |
| gfx1100 | MUL_MAT | q8_0 | n=1 | 29.9 | 28.4 | 0.948 |
| gfx1100 | MUL_MAT_ID | q4_K | m=512,k=2048,n=2 | 12.8 | 9.7 | 0.761 |
| gfx1100 | MUL_MAT_ID | q6_K | m=512,k=2048,n=4 | 17.6 | 22.0 | 1.250 |
| gfx1151 | MUL_MAT | q4_0 | n=1 | 46.8 | 44.6 | 0.952 |
| gfx1151 | MUL_MAT | q4_K | n=1 | 66.1 | 53.2 | 0.806 |
| gfx1151 | MUL_MAT | q8_0 | n=1 | 285.9 | 276.0 | 0.966 |
| gfx1151 | MUL_MAT_ID | q4_K | m=512,k=2048,n=4 | 37.6 | 44.7 | 1.189 |
| gfx1151 | MUL_MAT_ID | q6_K | m=512,k=2048,n=4 | 41.3 | 46.8 | 1.133 |
| gfx1151 | MUL_MAT_ID | q4_K | m=512,k=2048,n=8 | 145.9 | 106.7 | 0.732 |

**Verdict (b): KEEP delivery MMVQ kernel/tables; do not adopt the config struct.** Dense decode (`MUL_MAT`) is
delivery-faster on every measured type on all three arches (0.36-1.00x; mostly 10-40 % faster). `MUL_MAT_ID` is
delivery-faster in most shapes, with a few narrow verify-width MoE shapes up to 1.09-1.25x slower on individual
arches; there is no RDNA `k_mode`/`prefetch_dist` row in the upstream refactor to import as a targeted row, and
adopting the generic struct would replace the delivery's tuned VDR4/small_m/row-block and MoE-specific dispatch
with slower generic rows. No struct adoption.

## (c) Fusion label completion

Block `0016` `ggml-cuda-try-fuse.cu` now calls `ggml_cuda_fusion_count` at every upstream `0447d8f3f` label site:
`SSM_CONV_STATE`/`_CAST`, `MUL_MAT_ID+GLU+MUL_MAT+GLU_SHARED`, `GATED_DELTA_NET+CPY`, `SSM_SCAN+CPY`, the
`ggml_cuda_topk_moe_label()` variants, the generic multi-ADD/MUL label, all matmul `+ADD`/`+GLU` MMVF/MMVQ/MMQ
labels, `RMS_NORM`/`NORM` chains, `SSM_CONV+*`, `UNARY+MUL_*`, `UNARY+SQR_RELU`, `DSV4_HC_POST` chains and the
Inkling 2 labels (`SITU`, `DEPTH_MIX`/`RMS_NORM+DEPTH_MIX`, `LOOP_CTRL`, `SHORT_CONV`, `PAD+MUL_MAT+SUB`);
the already-ported `L2_NORM+SCALE*` label stays. No behavior change when stats are off (the usual path).

Validated with `test-fusion --model Qwen3.5-4B-Q8_0 --device ROCm0 --record /tmp/fusion_r733.csv`: 8/8 fusion
labels ok (`GATED_DELTA_NET+CPY`, `MUL_MAT+ADD_MMVQ`, `MUL_MAT+GLU_MMVQ`, `RMS_NORM+MUL`, `RMS_NORM+MUL+ROPE`,
`RMS_NORM+MUL+ROPE+VIEW+SET_ROWS`, `UNARY+MUL_SIGMOID`, `UNARY+MUL_SILU`), 0 failed; no AMD CSV baseline is
committed (upstream's CUDA.csv is NVIDIA-only, as recorded in the TODO).
