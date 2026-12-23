# 2026-12-23 — upstream `9eb67f8fe` RDNA3/4 and CDNA1 sparse-tile FA: op-level measurement and adoption (r608, `TODO` #484 / D407)

**Question (D407 / `TODO` #484).**  Upstream `9eb67f8fe` (#32741, HOP-8 #101) optimises the sparse-tile mask
compaction kernel and enables sparse-tile `FLASH_ATTN_EXT` on CDNA1 and RDNA2/3/4 with an arch-tuned dispatch
heuristic, replacing the GCN-only kernel-body guard.  The delivery's r401/D109 rule compiled the sparse-tile arm
out of RDNA builds (`#if defined(GGML_USE_HIP) && defined(GCN)` around the predicate, launcher and best-kernel
dispatch; no `..._tile_shall_use_sparse` in an RDNA `.so`).  HOP-8 carried the shared improvements and wrapped
upstream's RDNA dispatch block in the same GCN gate; no measurement had funded the RDNA/CDNA arm.

**Change measured.**  Remove the delivery GCN-only compile-time gates on the arm (HIP-only dispatch as upstream
`9eb67f8fe`), so gfx1201, gfx1100 and gfx1151 compile and run the sparse-tile path.  Three corrections were
required in the delivery port, all found by this measurement:
1. **F16-only kernel pair restored** (`ggml_cuda_flash_attn_ext_tile_may_use_sparse` requires
   `type_K == F16 && type_V == F16`, the upstream predicate the delivery port had widened).  A BF16 tile
   instantiation hits the BF16 loader's `static_assert(!use_sparse ...)` at compile time (the delivery's widened
   predicate built for the first time on RDNA).  A quantized native tile instance would be forced through a
   whole-cache F16 conversion while the dense path reads it natively: measured regressions q8_0/q4_0 sparse-hint
   decode `kv=4096,n_kv_max=2048,nb=1` gfx1201 `27.94 -> 49.36 us` and `29.24 -> 48.99 us` (1.7x slower),
   `kv=16384` `93.33 -> 114.51` / `95.82 -> 114.31 us` (1.2x slower); the dense native read stays.  F8_E4M3,
   F32 and BF16-without-native-MMA map to the F16 instance through `ggml_cuda_fattn_tile_type` and keep the arm.
   (The widened predicate also made two latent delivery bugs reachable on a non-F16 sparse instance: the V native
   dequant loader ignored `use_sparse` and dequantized the staged F16 buffer as q8_0, `ERR ~0.999`, and the node
   scratch did not reserve the forced F16 conversion buffer, page-faulting on a large prefill.  With the F16-only
   predicate neither instantiation is reachable; the V loader guard is kept as hardening.)
2. **Decode/verify band uniformity** (`GREEDY-PURITY.md` §127): the upstream RDNA4 heuristic's branch
   `2*n_kv_max <= n_kv < 4*n_kv_max → Q->ne[1]*n_kv_max <= n_kv` splits the band (n_q <= 2 sparse, n_q >= 4
   dense at a 2–4x ratio), and the best-kernel quantized-cache condition tests `Q->ne[1] > 2`.  Both now evaluate
   the width as the decode width (`n_q = 1`) for `Q->ne[1] <= 8`; prefill keeps its own width.  This keeps a
   decode and its verify on one arm (invariant 1) without changing any measured sparse-model result here.
3. **Latent defect note**: no other delivery gate or file needed changing; `check-shlib-symbols.sh` stays green
   and the RDNA `.so` now carries `ggml_cuda_flash_attn_ext_tile_shall_use_sparse` as well as the MMA sibling.

**Oracles and results.**  All three arches, ROCm 10.2.0, one `test-backend-ops -b ROCm0` run per box:

| box | `test-backend-ops -o FLASH_ATTN_EXT` | `FAIL` |
|---|---|---|
| gfx1201 (R9700, local) | 8024 cases OK (including every sparse-hint case) | 0 |
| gfx1100 (`fingon`) | 7968 cases OK | 0 |
| gfx1151 (`halo`) | 7968 cases OK | 0 |

Perf A/B: baseline is the r607 build (`test-backend-ops perf -o FLASH_ATTN_EXT -p 'n_kv_max=[1-9]'`; 43 matched
cases per box), candidate is the same tree with the RDNA sparse-tile enablement.  Values are us/run.  The dense
baseline scales with `n_kv`; the sparse arm is flat in `n_kv` up to `n_kv_max` + compaction, so the win grows
with depth.  Representative F16 cases:

| shape (`hsk`/GQA, `kv`, `nb`, `n_kv_max`) | gfx1201 base → final | gfx1100 base → final | gfx1151 base → final |
|---|---|---|---|
| 256/12, 16384, 1, 2048 | 82.66 → 22.73 (3.64x) | 57.65 → 25.00 (2.31x) | 112.26 → 27.12 (4.14x) |
| 256/12, 32768, 1, 2048 | 177.40 → 23.65 (7.50x) | 108.55 → 24.78 (4.38x) | 293.24 → 27.43 (10.69x) |
| 256/12, 32768, 8, 2048 | 302.80 → 89.68 (3.38x) | 733.04 → 74.54 (9.83x) | 1603.47 → 141.27 (11.35x) |
| 256/12, 32768, 16, 2048 | 374.60 → 151.75 (2.47x) | 2241.77 → 129.04 (17.37x) | 4684.61 → 315.98 (14.83x) |
| 256/12, 65536, 1, 2048 | 323.59 → 23.50 (13.77x) | 212.45 → 25.50 (8.33x) | 573.87 → 28.59 (20.07x) |
| 256/12, 65536, 8, 2048 | 596.05 → 92.20 (6.46x) | 1623.44 → 76.56 (21.20x) | 3274.61 → 159.51 (20.53x) |
| 512/8, 32768, 1, 512 | 95.79 → 21.36 (4.48x) | 69.73 → 20.68 (3.37x) | 400.55 → 18.41 (21.76x) |
| 576/16 MLA, 32768, 1, 512 | 117.87 → 30.79 (3.83x) | 96.81 → 26.04 (3.72x) | 211.31 → 22.72 (9.30x) |

Boundary observations (recorded, not hidden): on gfx1201 `hsk=576/512`, `kv=4096`, `nb=1`, `n_kv_max=512` the
sparse arm is 25.75 → 30.26 us (0.85x, the 8x ratio boundary where the dense kernel is still faster); gfx1100 has
21.95 → 24.39 us at `hsk=256, kv=4096, nb=1` and 45.53 → 48.01 us for q4_0 there; gfx1151 wins every measured
sparse case including the 4096 ones (34.08 → 27.85 us).  On gfx1100/gfx1151 the best-kernel sparse routing also
makes q4_0/f8_e4m3 sparse-hint decode read the tile kernel (the F16-only dispatch keeps them dense but on the
tile instance): e.g. gfx1100 q4_0 `kv=32768,nb=1` 276.80 → 190.99 us (1.45x) and f8_e4m3 359.25 → 277.54 us
(1.29x).  Every unsupported/neutral case is inside noise or the recorded 4096 boundary; no quantized q8_0/q4_0
regression remains after the F16-only predicate (gfx1201 q8_0/q4_0 stay at the dense native rate).

**End-to-end reach.**  No GGUF held on this fleet carries a sparse-hint graph (`n_kv_max > 0` is set by the
DeepSeek-4/4.1, Kimi-K3.1, GLM-5-Next and HY-V4-Flash builders); every delivery-validated model takes the same
kernels as before, so the canonical coherence (`111 chars sha=7e6229b260f6` gfx1201/gfx1151, `116 chars
sha=0fcee4c7c9cb` gfx1100) and canonical prefill-logit gate (`0.000000 / 100.000 %`, base PPL 5.9322) cannot see
the arm and the FA op matrix is its oracle.  The default-on numeric register carries the row
`r608-sparse-tile-fa` (family-switch: inert on local validated models, sparse tile family on sparse-hint models).

**Record.**  `WORKLOG.md` 261223.010; `INVARIANTS.md` r608; `GREEDY-PURITY.md` §127;
`archive/work/upstream-rebase-261220/DECISIONS.md` D407; `patches/README.md` 261223.010; `TODO.md` #484 retired.
