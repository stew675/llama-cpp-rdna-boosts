# 2026-12-28 — PR #679: RDNA4 4-head lightning-indexer kernels and Q8_0 KV/indexer decode paths (r680)

**`WORKLOG.md` 261228.008** + [`archive/work/pr-679-indexer-gfx12-q8-r674/RESOLUTION.md`](../archive/work/pr-679-indexer-gfx12-q8-r674/RESOLUTION.md).
Contributor PR #679 (`@briansp2020`, `register`) folded into blocks `0000` (FA sparse tile loader + op matrix) and
`0012` (RDNA4 indexer kernels, NemoChonk Q8_0 indexer/attention routing, helper declaration).  No block added,
renumbered or retired; no CLI option or `#define`.

## Box and pinned state

2x Radeon AI PRO R9700 (`gfx1201`, 32 GiB), ROCm 10.2, `-sm tensor -c 262144 -np 4 -kvu -ub 1024` (MTP-3 for
Nano decode: `--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.05`), greedy, one fresh
`llama-server` per arm, `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`, Nano UD-Q4_K_XL.  KLD points on Nano
Q8_K_XL one GPU `-ncmoe 40 -lme mirror`.

## 0001 -- RDNA4 4-head lightning-indexer kernels (bit-identical)

`lix` harness (`archive/work/pr-679-indexer-gfx12-q8-r674/logs/lix.cpp`): 110/110 F16/F32 output hashes identical
to r679 (Q8_0 hashes match the PR's `lix-hashes.txt`).  F16 KLD two-build A/B (r679 base -> r680):
**0.000000 / 100.000 %** at `--ctx 4096 --chunks 1 --ub 1024` (base PPL 7.2096) and `-ub 16` (-0.000001 /
100.000 %).  F16 KV MTP-3 end to end: 131K prefill **2851 -> 3002 t/s (+5.3 %)**, 32K **3850 -> 3892 (+1.1 %)**,
decode flat (111.8 vs 112.8 t/s at 131K, identical draft acceptance 549/327).

## 0002 + 0003 -- Q8_0 KV decode paths (and the prefill adaptation)

PR-as-submitted (0003 dense WMMA at every width) vs r679 on 2x R9700 Q8_0 KV, MTP-3:

| depth | arm | prefill t/s | decode t/s | ms/step | VRAM peak (MiB, fuller GPU) |
|---|---:|---:|---:|---:|---:|
| 32K | r679 | 3883 | 106.3 | 23.44 | 29697 |
| 32K | PR default | 3914 | 114.0 | 21.84 | 31400 |
| 32K | 0002 off (`FA_TILE_Q8_SPARSE=0`) | 3908 | 108.6 | 23.30 | 31401 |
| 32K | 0003 off (`LIGHTNING_INDEXER4_Q8=0`) | 3867 | 106.6 | 23.17 | 29698 |
| 131K | r679 | 2851 | 95.8 | 28.14 | 30129 |
| 131K | PR default | 2984 | 108.9 | 24.37 | 31756 |
| 131K | 0002 off | 2987 | 98.4 | 26.28 | 31766 |
| 131K | 0003 off | 2866 | 103.4 | 26.63 | 30120 |
| 131K | both off | 2880 | 98.1 | 27.48 | 30130 |

The dense Q8_0 indexer score matrix at prefill costs **+1.7 GiB** VRAM (`-ub 1024`) and **OOMs the 2x R9700
262144-context `-ub 2048` shape at startup** (`-ub 2048`: r679 4304 t/s, 30009/30269 MiB; PR default failed
allocating the 883 MiB MTP draft compute buffer on device 1 with 886 MiB free; 0003 off 4291 t/s, 30010/30270 MiB).
Integration therefore gates the Q8_0 WMMA indexer to decode/verify width (`tokens <= 8`, `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0`
restores filtered/generic) and keeps the fused filtered op at prefill:

| depth | adapted r680 | prefill t/s | decode t/s | ms/step | VRAM peak (MiB) |
|---|---:|---:|---:|---:|---:|
| 32K | adapted default | 3868 | 111.3 | 22.29 | 29711 |
| 131K | adapted default | 2844 | 116.4 | 24.88 | 30129 |
| 32K `-ub 2048` | adapted default | 4265 | 113.5 | 23.42 | 30270 |

The Q8_0 sparse tile arm (0002) itself is the decode/verify-width path (`GGML_CUDA_FA_TILE_Q8_SPARSE=0` restores
`kv_rows`); the Q8_0 indexer WMMA path adds ~1.5 ms/step at 131K over 0002 alone (26.63 -> 24.37 combined).  All
three access codes were found in every run; no GPU faults.

## Numeric points and text anchors

- `r680-rdna4-indexer-kernels` (`exact`): F16 two-build A/B 0.000000 / 100.000 % (ub1024, base PPL 7.2096).
- `r680-q8-sparse-tile` (`family-switch`, `--ab "GGML_CUDA_FA_TILE_Q8_SPARSE=0" --family-switch --ub 8
  --control-ub 4 --kv q8_0 --ctx 4096 --chunks 1`): base PPL 7.2090, control PPL 7.2101, candidate
  **0.000569 / 99.218 %** (control 0.620e-3 / 98.779 %) PASS.
- `r680-q8-wmma-indexer` (`family-switch`, `--ab "GGML_CUDA_LIGHTNING_INDEXER4_Q8=0" --family-switch --ub 4
  --control-ub 2 --kv q8_0 --ctx 4096 --chunks 1`): base/control PPL 7.2181, candidate **0.000447 / 99.072 %**
  (control -0.000000 / 99.951 %) PASS.
- Gate 91 q8_0 anchors unchanged for the pinned prompts (short `593 chars sha=6ef84c3c8334`, 8K `110 chars
  sha=c9756d944848`, 131K n=64 `329 chars sha=271c568b23d5`; 131K n=512 default `acac3d4cf8ae`, nospares/bothoff
  `68845f618b70`; F16 8K default `c9756d944848` vs nospares `6dc6594e5d70`).  Gate 91 extended and PASS (37 checks).

## Checks

`test-backend-ops -o LIGHTNING_INDEXER` **374/374**, `-o FLASH_ATTN_EXT` **8167/8167** (72 new Q8_0 sparse cases;
baseline r679 was 8095); `gate-spec-purity.sh --no-probe` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`, four
axes all PASS); 0 GPU faults.  Full release-gate record in `WORKLOG.md` 261228.008/009.
