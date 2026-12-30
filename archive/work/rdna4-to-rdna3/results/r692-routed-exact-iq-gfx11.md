# r692 — I3 pilot: exact routed-expert IQ/Q2_0 INT8-WMMA kernels on gfx11 (RDNA3_0 + RDNA3_5)

Date: 2026-12-29.  Local candidate tree: r692 (`78a5a0f94daa4931600115e300bbd6ac5aed4fea`, derived tip
`36f57a32e`; build `36f57a32e` on `fingon`, build `62296b893` on `halo` — `mmb.cu` is byte-identical between
r690 and r692, so the same patch was applied on halo's r690 tree).  **Experimental, backed up at
`../patches/2026-12-29-routed-exact-iq-gfx11.diff` (`sha256 9ce8322f60afe8036133b3c9dd61bc318680c5a4bc6d9f5157e20f578230adcd`);
NOT folded into the delivery / NOT committed / NOT published.**

> **UPDATE (r692 release):** this result was folded into block `0016` and **shipped in release
> `v20-96585a55b-r692`** (tree `527906a1f3115d23c46d4bb12416fec5a020eabd`, derived tip `e0e7ee1df`); the
> release patch `patches/0016-*.patch` and `DIAGNOSTIC.md` §10.12 / `ENVIRONMENT.md` §10.11 / `scripts/numeric-defaults.tsv`
> (`r692-routed-iq-gfx11`, `r692-routed-q20-rdna35`) are the source of truth.  The "not folded / not committed"
> wording below reflects the pre-release state of this record (WORKLOG 261229.020).

## What was ported

`ggml/src/ggml-cuda/mmb.cu`'s gfx11 routed-expert exact INT8-WMMA harness (`mmb_routed_exact_gemm_kernel` /
`mmb_routed_exact_glu_kernel`, `WTYPE 0=IQ4_NL, 1=IQ4_XS, 2=MXFP4`) gains six more exact types:

| WTYPE | type | block | layout / arithmetic |
|---|---|---|---|
| 3 | `IQ3_S` | 110 B / 256 | `mmb_iq3s_load_q64` (already in mmb.cu for the gfx11 dense exact IQ3_S path), per-32 `d*(1+2*sc)` |
| 4 | `IQ3_XXS` | 98 B / 256 | grid `iq3xxs_grid[256]` cached in LDS, `apply_signs`, per-32 `(ls*d + d/2)/2` (matches stock MMQ) |
| 5 | `Q2_0` | 18 B / 64 | `(c-1)*d` via `v_perm` LUT, one `d` per 64-value block |
| 6 | `IQ2_S` | 82 B / 256 | stock MMQ's re-quantised LUT (`{8,25,43} -> {16,50,86}` max half / rounded min half), shared scale `d*smax/16` per 32 |
| 7 | `IQ2_XS` | 74 B / 256 | same re-quantised LUT, uint16 grid/sign words |
| 8 | `IQ2_XXS` | 66 B / 256 | grid `iq2xxs_grid[256]` cached in LDS, exact `d*ls/8` per 32 (matches stock MMQ) |

Each type has a default-ON env kill switch (restores the stock MMQ route):
`GGML_CUDA_MMB_ROUTED_IQ3S`, `_IQ3XXS`, `_Q20`, `_IQ2S`, `_IQ2XS`, `_IQ2XXS` (all default 1).

Also in the same diff (bug exposed by Flash-Next on gfx1151, **must travel with it**):
`ggml_cuda_mul_mat_id_mmb_glu` hoisted `mmb_q80_i8_activation(ctx, src1, K, n_rows_x, stream)` to *before* the
plain `ggml_cuda_pool_alloc` temporaries (right after `ggml_cuda_mmb_slot_reserve`).  `mmb_q80_i8_activation`
may push its long-lived activation cache block on the pool stack on a cache miss; acquiring it after
`ids_src1/ids_dst/bounds/tile_spec/desc_big/desc_small` made the scope-exit free of `desc_small` trip the VMM
pool's LIFO assert on Flash-Next (`pool free OUT OF ORDER: freeing 4224 bytes at offset 88980864, newest
allocation at offset 94879104`).  Qwen4's graph had hidden the bug because an earlier MMB op had already
populated the activation cache entry; Flash-Next's GLU was the first reader of its gate/up input.

## Model coverage reached (routed `ffn_*_exps` tensors)

| pack | routed types before | covered now |
|---|---|---|
| Qwen4 35B-A3B GSQ-RCO-IQ3_S | none (IQ4_NL/IQ4_XS/MXFP4 only) | IQ3_S / IQ3_XXS / IQ2_S / IQ2_XS / IQ2_XXS routed tensors covered (census below); the pack's one IQ1_M and one Q4_K routed layer stay on stock MMQ |
| NemoChonk GSQ-RCO-IQ3_S | none | **all routed tensors**: IQ3_S (25), IQ3_XXS (24), IQ2_S (6), IQ2_XXS (1) |
| Flash-Next GSQ-IQ3_XXS | IQ4_NL down only | down: IQ4_NL x18 (already) + **Q2_0 x30**; gate/up: IQ3_S x13, IQ3_XXS x6, IQ2_S x10, IQ2_XS x10, IQ2_XXS x9 — **all** 48 gate/up tensors covered |
| Qwen4 UD-Q4_K_S / Q4_K_M / Q4_K_XL | none | **still stock MMQ**: routed Q4_K (gate/up) and Q5_K (down) need a routed DS4/k-quant kernel (see residuals) |

Model census (`GGML_CUDA_MMB_LOG=1`, `-lv 4`, `MMB_ROUTED_EXACT_CENSUS`):

* Qwen4 GSQ (fingon): `iq3s=(gemm_big=360,gemm_small=360,glu_big=260,glu_small=260) iq3xxs=(gemm 20/20, glu
  70/70) iq2s=(gemm 10/10, glu 20/20) iq2xs=(glu 10/10) iq2xxs=(glu 20/20)`.
* Flash-Next (halo): `iq4nl=(gemm 51/51) iq3s=(glu 39/39) iq3xxs=(glu 15/15) q20=(gemm 90/90)
  iq2s=(glu 30/30) iq2xs=(glu 30/30) iq2xxs=(glu 27/27)`.

## Fidelity oracles (all PASS, bit-rounding-level exact vs stock MMQ)

1. **Op matrix** `test-backend-ops test -o MUL_MAT_ID -p type_a=<t>` with `GGML_CUDA_MMB_MIN_T=1` (the default
   routed floor is 512, so the stock matrix otherwise never reaches the routed MMB path).  Result on **both**
   gfx1100 (`fingon`) and gfx1151 (`halo`); logs `r692-routed-iq-opmatrix-{gfx1100,halo}-<t>.txt`:
   `iq3_s` 27/27, `iq3_xxs` 14/14, `q2_0` 79/79, `iq2_s` 14/14, `iq2_xs` 19/19, `iq2_xxs` 88/88; census shows
   the new kernels fired (e.g. gfx1100 30 iq3s, 10 iq3xxs, 76 q20, 10 iq2s, 24 iq2xs, 90 iq2xxs launches).
   Regression on the old types with `MIN_T=1`: `iq4_nl` 22/22, `iq4_xs` 42/42, `mxfp4` 134/134.  Default
   `MIN_T` `iq3_s` 27/27.
2. **Greedy text** (`prompts/prose-rdna-boosts.txt -n 16 --seed 42 --temp 0`, q8_0 KV, no `-lv`, fresh
   process) — identical with the new types ON and with all six switches OFF:
   * Qwen4 GSQ (gfx1100, `-ub 512`): `97 chars sha=01bd36d716b0` both arms;
   * Flash-Next (gfx1151, `-ot per_layer_token_embd.*=CPU -b/-ub 2048`): `82 chars sha=7a8734a9f1a6` both arms;
   * NemoChonk GSQ (gfx1100, `-ncmoe 40 --host-experts auto -lm dio`): `86 chars sha=03538c6bf922` both arms.
3. **Prefill-logit KLD gate** (`--ctx 8192 --chunks 10 --kv q8_0`, `--record --ab "<all six switches=0>"`,
   base = stock MMQ arm, candidate = default):
   * Qwen4 GSQ gfx1100: base PPL 5.8642, mean KLD **-0.000010** / same-top-p **100.000 %** (PASS; meta
     `r692-routed-iq-qwen4-kld.meta`);
   * Flash-Next gfx1151 (pins `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`, `--extra "-ot
     per_layer_token_embd.*=CPU"`): base PPL 3.5218, mean KLD **-0.000000** / same-top-p **100.000 %** (PASS;
     meta `r692-routed-iq-flashnext-kld.meta`).
4. **`llama-batched-bench`** Qwen4 GSQ gfx1100 (`-b 2048 -ub 512 -c 40960 -npp 512,2048 -ntg 32 -npl 1,4,8`):
   S_PP off→on 512/B1 1598→1664, B4 3326→3380, B8 3525→3591; 2048/B1 3435→3374 (single cold outlier), B4
   3632→3731 (+2.7 %), B8 3614→3756 (+3.9 %); S_TG unchanged in every row (482.5 vs 481.5 etc.).
5. `scripts/check-shlib-symbols.sh` on the fingon build: all 16 shared libs resolve every symbol.  No GPU
   faults (`check-gpu-faults.sh` via the gate: clean on both boxes).

## Performance (interleaved rounds, one job at a time, `ROCBLAS_USE_HIPBLASLT=0`)

**Qwen4 35B-A3B GSQ-RCO-IQ3_S — `fingon` gfx1100, `-ctk/-ctv q8_0 -b 2048 -ub 512`, `-r 1` × 2 rounds:**

| test | all new OFF (t/s) | all new ON (t/s) | delta |
|---|---:|---:|---:|
| pp512 | 2812.3 / 2908.0 | 2948.3 / 3003.1 | +3.3..+4.8 % |
| pp4096 | 3619.2 / 3666.4 | 3717.2 / 3823.3 | +2.7..+4.3 % |
| pp16384 | 3686.6 / 3695.0 | 3816.0 / 3826.4 | +3.5 % |
| pp32768 | 3615.8 / 3621.6 | 3747.1 / 3737.2 | +3.2..+3.6 % |
| tg128 (`-r 2`) | 146.28 ± 2.37 | 146.22 ± 1.83 | flat (prefill-only path, as expected) |

(Earlier single-type IQ3_S-only round: pp512 2589→2662, pp4096 3586→3648, pp16384 3667→3752.)

**Flash-Next GSQ-IQ3_XXS — `halo` gfx1151, `-ot per_layer_token_embd.*=CPU -ctk/-ctv q8_0 -b/-ub 2048 -p 4096
-n 0 -r 1`, `MOE_EXPERT_HEATMAP=load`:**

| round | all new OFF (pp4096 t/s) | all new ON (pp4096 t/s) | delta |
|---|---:|---:|---:|
| 1 | 795.33 | 918.12 | **+15.4 %** |
| 2 | 789.88 | 918.79 | **+16.3 %** |

**NemoChonk GSQ-RCO-IQ3_S — `fingon` gfx1100, `-ncmoe 40 --host-experts auto -lm dio -b 2048 -ub 512 -p 512`:**
808.12 / 822.75 OFF vs 805.49 / 794.78 ON — flat/noisy, **not a kernel verdict**: at `-ncmoe 40` fingon's 24 GiB
VRAM holds only part of the 37 GiB pack, so the routed experts that fire MMB are overlapped with host read
traffic.  The GPU-resident form of NemoChonk GSQ is on `halo` (123 GiB unified), where the pack is not present;
its routed types are all covered (census above) and the exactness oracle is the Qwen4/Flash-Next KLD rows.

## Residuals / next steps for I3

* **Routed k-quants Q4_K / Q5_K / Q6_K on gfx11** (Qwen4 UD-Q4_K_S / Q4_K_M / Q4_K_XL routed experts; Q4_K_S is
  22 GiB and fits `fingon`): not covered by this diff.  Needs a routed version of the gfx11 dense
  `mmb_kquant_exact_gemm_kernel` (DS4 activation half2(d,sum) for Q4_K/Q5_K, D4 + per-16 int8 scales for Q6_K)
  with routed descriptors/bounds and a fused GLU variant.  Plan is clear; not started.
* `IQ1_M` / `IQ2_XXS`/`IQ2_XS` on RDNA4 are still not in the RDNA4 `mkqi` set either; IQ1_M remains stock MMQ on
  both.
* gfx1100 Flash-Next arm still owed (70.62 GiB > 64 GiB host RAM on `fingon`).
* Promoting this to the delivery requires (not done, maintainer permission): fold into block `0006` (the
  `mmq-moe-kq` / `mmb` routed layer) or its owning block, `DIAGNOSTIC.md` entries for the six kill switches,
  `scripts/numeric-defaults.tsv` rows (`class=exact`, KLD 0.000000/100 %), `patches/README.md` block note + an
  `INVARIANTS.md` entry, and `scripts/validate-set.sh`.
