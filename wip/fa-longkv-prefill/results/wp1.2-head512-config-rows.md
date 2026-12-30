# WP1.2 — head-512 generic-row config experiments (2026-12-30)

Box: `radix`, 1× R9700 / gfx1201, ROCm 10.2, idle box, sequential runs.
ROCm: `/home/stew675/llama.cpp/build-rocm`, `HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0`.
Model-shaped op case: `test-backend-ops perf -o FLASH_ATTN_EXT -p 'hsk=512.*fullmask=1'`
(head 512, hsv 512, 2 KV heads / 16 Q heads = GQA 8, q8_0 K/V, model layout
`permute={0,2,1,3}`, `kv_view=0`, packed all-zero fullmask), kv = 16384/65536, nb = 512/2048.
`GGML_CUDA_FA_EXP_512` was a temporary compile-time hook in `fattn-mma-f16.cuh` + `fattn.cu` +
`fattn-mma-f16-instance-q8_0-q8_0-ncols1_4-ncols2_8.cu` (defined only in those two TUs so each
row experiment rebuilt two TUs, not all ~1000 FA instances).  The hook was removed before the WP2
validation so the `GGML_CUDA_PP_ATTN=0` fallback is the r697 row again; it is **not** in the
snapshot patch.

## Baseline (r697 exact row, WP1.1 native q8_0 read active)

r697 RDNA4 head-512 ncols=32 row: `(nthreads=128, occupancy=2, nbatch_fa=32, K2=128, V2=128,
comb=64, nstages=1, Q_in_reg=true)` — 256 VGPR, 1312 B/thread scratch.  From WP0 (`wp0-baseline.md`):

| point | r697 staged | r697 native q8_0 (WP1.1) | Vulkan |
|---|---:|---:|---:|
| kv=16384, nb=512  | 15.80 ms / 17.40 TF | 13.33 ms / 20.62 TF | 5.54 ms / 49.65 TF |
| kv=16384, nb=2048 | 60.16 ms / 18.28 TF | 50.77 ms / 21.66 TF | 21.25 ms / 51.74 TF |
| kv=65536, nb=512  | 64.35 ms / 17.09 TF | 56.51 ms / 19.46 TF | 21.95 ms / 50.08 TF |
| kv=65536, nb=2048 | 246.41 ms / 17.85 TF | 219.12 ms / 20.07 TF | 86.02 ms / 51.13 TF |

## Family-switch row results

All rows are `Q_in_reg=false` (Q in LDS), `nstages=1`.  `nthreads=256, occupancy=1,
nbatch_fa=64, comb=64` fixed except where noted.  Raw logs:
`results/raw/wp1.2-proto-k2-96-v2-64-fullmask.log`,
`results/raw/wp1.2-k2-64-v2-64-fullmask.log`.

| row (nt, occ, nbfa, K2, V2, comb, ns, Qreg) | kv=16384 nb512 | kv=16384 nb2048 | kv=65536 nb512 | kv=65536 nb2048 |
|---|---:|---:|---:|---:|
| `(256,1,64,64,64,64,1,false)` (best) | **35.87 TF** / 7663 µs | **35.13 TF** / 31302 µs | **26.94 TF** / 40818 µs | **34.51 TF** / 127456 µs |
| `(256,1,64,96,64,64,1,false)` (predecessor row) | 30.57 TF / 8992 µs | 34.15 TF / 32195 µs | 23.83 TF / 46148 µs | 28.83 TF / 152538 µs |
| `(256,1,64,64,32,64,1,false)` (V2=32) | — | 31.25 TF | — | 22.48 TF |

Variants that exceeded the **64 KiB per-block LDS cap** (ROCm launch error, no number):
K2=128/V2=64, K2=64/V2=128, K2=128/V2=128, nbatch_fa=128, comb=128.  For Q_in_reg=false the
generic kernel's shared-memory sum is Q (`ncols*(DKQ/2+4)*4` = 33,280 B at ncols=32) + one-stage
KV (`nbatch_fa*max(K2+4,V2+4)*4` = 17,408 B at K2=V2=64) + mask/metadata (`~628 B`) = 51,316 B;
K2 or V2 = 128 puts KV alone at 33,792 B (total ~67.7 KB), nbatch_fa=128 puts KV at 34,816 B
(total ~69.2 KB), comb=128 puts the combine buffer alone at 67,584 B.  The exact-preserving
`Q_in_reg=false` twin of the r697 row has the same problem (33.3 KB Q + 33.8 KB KV), and the
predecessor already recorded it slower at depth; no exact lattice/scheduling-fence row was found
that both fits and beats the r697 row.

## Reading

* The best family-switch row (`K2=V2=64, Q_in_reg=false`) is ~**1.7–1.9×** the r697 native op at
  kv16K (35.9 vs 20.6 TF nb512; 35.1 vs 21.7 nb2048) and kv65K (34.5 vs 20.1 TF nb2048), but is
  still ~20–40 % below Vulkan at the op level (Vulkan ~50 TF) and its `nbatch_fa=64` / Q-in-LDS
  geometry leaves the deep gap structural.
* It is a **family switch** (Q in LDS + `nbatch_fa=64` changes the K/V reduction order vs the r697
  row), so a delivery candidate would owe the family-switch KLD record.  It was not taken further
  as a separate candidate because WP2's dedicated head-512 kernel beat it at both depths and on the
  end-to-end model; the row is recorded as the WP1.2 comparison/fallback benchmark.
* `static` shared-memory budget was the binding constraint for every larger-batch variant; any
  future generic-row work must either stay inside ~51 KB or shrink the staged Q/KV alone, which is
  why WP2 moved to a dedicated warp-pair D-split kernel instead of Q-in-LDS.
