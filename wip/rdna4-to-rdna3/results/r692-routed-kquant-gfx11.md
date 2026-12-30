# r692 — I3 residual: routed-expert Q4_K / Q5_K / Q6_K exact INT8-WMMA on gfx11

Date: 2026-12-29. Delivery tree: `v20-96585a55b-r692` (tree
`527906a1f3115d23c46d4bb12416fec5a020eabd`, derived tip `e0e7ee1df`, base `96585a55b`); experimental build
`e0e7ee1df` + the campaign diff on `fingon` (gfx1100, RX 7900 XTX, 24 GiB) and `halo` (gfx1151, Radeon 8060S,
123 GiB unified).  **Experimental only:** the patch is a campaign backup under
[`../patches/2026-12-29-routed-kquant-gfx11.diff`](../patches/2026-12-29-routed-kquant-gfx11.diff)
(sha256 `4497497683e3c3d64466af73e2d2a74aa8962fcdfe6b57aee94976d094033ce9`); it is **not** folded into the
delivery, committed, pushed, tagged or released, and no new env/option/block/TODO was created.  Both boxes
were restored to clean r692 `e0e7ee1df` and rebuilt afterwards.

## What was ported

`ggml/src/ggml-cuda/mmb.cu`'s gfx11 routed-expert exact INT8-WMMA harness gains the k-quant family, matching
the existing dense gfx11 exact INT8-WMMA arithmetic:

| WTYPE | type | block | activation layout | weight arithmetic |
|---|---|---|---|---|
| 9 | `Q4_K` | 144 B / 256 | DS4: per-32 `half2(d, sum_q*d)` | `d*sc` / `-dmin*m` half2 per 32; `fmaf`-style `dm.x*dsB.x*cf + dm.y*dsB.y` |
| 10 | `Q5_K` | 176 B / 256 | DS4 (same as Q4_K) | same DS4 scales, 5-bit qs/qh unpack via `q5pair` |
| 11 | `Q6_K` | 210 B / 256 | D4: per-32 float `d` | per-16 int8 scale × `half(d)`, centred `q-32` codes, two WMMAs per 32-K block |

Both `mmb_routed_exact_gemm_kernel` and `mmb_routed_exact_glu_kernel` are extended (big `BM=128/BN=128` and
small `BM=64/BN=32` tiles; the GLU kernel `BN=128/32`), with the existing routed descriptors/bounds, expert
arena/`prs` slots and skipped-slot output contract.  The routed path selects
`mmb_kquant_i8_activation<true>` for Q4_K/Q5_K and `<false>` for Q6_K before its plain pool allocations (the
same pool-LIFO rule as the IQ/Q2_0 routed patch); `ggml_cuda_mmb_supported_mmid`,
`ggml_cuda_mmb_routed_weight_ok` and `ggml_cuda_mmb_supported_glu` admit the three types with the 16-byte
(Q4_K/Q5_K) / 2-byte (Q6_K) alignment and `K % 256 == 0` checks.  No new environment variable was added:
`GGML_CUDA_MMB_ROUTED=0` disables the whole routed MMB path, and `GGML_CUDA_MMB_TYPES=<csv>` excludes the
k-quant types for an isolated A/B.  The new `sw_h2`/`sw_f`/`sx_r` shared arrays are sized/zeroed only under
`WTYPE >= 9` so the IQ/MXFP4 instantiations keep their previous resource footprint.

Census line extended (existing `GGML_CUDA_MMB_LOG=1` line):
`MMB_ROUTED_EXACT_CENSUS dev=D exact_per32=1 launches=... ... q4k=(gemm_big=..,gemm_small=..,glu_big=..,glu_small=..) q5k=(...) q6k=(...)`.

## Model coverage reached

| Qwen4 35B-A3B pack | routed gate/up | routed down | routed-kquant coverage |
|---|---|---|---|
| UD-Q4_K_S | Q4_K x32, IQ4_XS x8, Q5_K x1 | Q5_K x41 | Q4_K + Q5_K covered; IQ4_XS was already exact |
| UD-Q4_K_M | Q4_K x24, Q5_K x9, IQ4_XS x8 | Q5_K x33, Q6_K x8 | Q4_K + Q5_K + Q6_K covered |
| UD-Q4_K_XL | Q4_K x24, Q5_K x17 | Q5_K x17, Q6_K x24 | same three kernel types (not separately timed) |

Qwen4 GSQ-RCO-IQ3_S has one Q4_K routed layer in the file header but the pp512 census shows `q4k=(0,0,0,0)`
(that tensor does not reach the routed prefill path on this shape); its shared-code text anchor is unchanged.

## Oracles

### Op matrix (both boxes, `GGML_CUDA_MMB_MIN_T=1`, `GGML_CUDA_MMB_LOG=1`, pins)

| type | fingon gfx1100 | halo gfx1151 |
|---|---|---|
| `MUL_MAT_ID -p type_a=q4_K` | **181/181** | **181/181** |
| `MUL_MAT_ID -p type_a=q5_K` | **24/24** | **24/24** |
| `MUL_MAT_ID -p type_a=q6_K` | **24/24** | **24/24** |
| `MUL_MAT_FUSION -p type=q4_K` (routed `q4k` GLU fires) | **170/170** | **170/170** |

The census confirms the kernels fire (e.g. q4_K 75 big+75 small gemm launches; fusion q4_K has
`glu_big=18,glu_small=18`).  A temporary extra `MUL_MAT_FUSION` case for routed `Q6_K` and `Q5_K` also passed
(`22/22` and `21/21`, census `q6k=(glu 3/3)`, `q5k=(glu 2/2)`) on fingon; the temporary test case was reverted
and is not part of the patch.  Logs: `r692-routed-kquant-opmatrix-{gfx1100,halo}-{q4_k,q5_k,q6_k}.txt`,
`...-fusion-q4_k.txt`.

### Greedy text (fresh process, `prompts/prose-rdna-boosts.txt -n 16 --seed 42 --temp 0`, no `-lv`, q8_0 KV)

| model / box | default | routed path off (`GGML_CUDA_MMB_ROUTED=0`) |
|---|---|---|
| Qwen4 UD-Q4_K_S, fingon (`-ub 512`) | `106 chars sha=03b1af935ca0` | `106 chars sha=03b1af935ca0` |
| Qwen4 UD-Q4_K_M, fingon (`-ub 512`) | `94 chars sha=6eb2f35ba14d` | `94 chars sha=6eb2f35ba14d` |
| Qwen4 UD-Q4_K_M, halo (`-ub 512`) | `96 chars sha=711e2772efd3` | `96 chars sha=711e2772efd3` |

Shared-code neutrality anchors unchanged on the non-k-quant paths: Qwen4 GSQ fingon `97 chars sha=01bd36d716b0`,
Qwen4 GSQ halo `90 chars sha=705847fd24a5`, Flash-Next GSQ-IQ3_XXS halo `82 chars sha=7a8734a9f1a6`.
Logs: `r692-routed-kquant-qwen4q4ks-text-{on,off}.log`, `...qwen4q4km-text-{on,off}.log`,
`...qwen4q4km-halo-text-{on,off}.log`, `...qwen4gsq-{fingon,halo}-text.log`, `...flashnext-halo-text.log`.

### Prefill-logit KLD exact-fallback (`--ab "GGML_CUDA_MMB_ROUTED=0"`, kv q8_0, ctx 8192, chunks 10, `ROCBLAS_USE_HIPBLASLT=0,MOE_EXPERT_HEATMAP=load`)

| model / box | base PPL | candidate (default) | verdict |
|---|---:|---|---|
| Qwen4 UD-Q4_K_S, fingon gfx1100 | 5.8109 | **-0.000010 / 100.000 %** | PASS |
| Qwen4 UD-Q4_K_M, fingon gfx1100 | 5.8062 | **-0.000000 / 99.993 %** | PASS |
| Qwen4 UD-Q4_K_M, halo gfx1151 | 5.7998 | **0.000000 / 99.995 %** | PASS |

The prefill logits, prompt and routed path are bit-rounding-level identical to stock MMQ on both arches; GPU
kernel journals clean in every gate run.  Logs: `r692-routed-kquant-qwen4q4ks-kld-exact.log` + `.meta`,
`...qwen4q4km-kld-exact.log` + `.meta`, `...qwen4q4km-halo-kld-exact.log` + `.meta`.

### Mechanism censuses (`GGML_CUDA_MMB_LOG=1`)

* Qwen4 Q4_K_S fingon (`pp512`): `q4k=(gemm 0/0, glu 62/62) q5k=(gemm 78/78, glu 0/0) q6k=(0) iq4xs=(glu 16/16)`.
* Qwen4 Q4_K_M fingon & halo (`pp512`): `q4k=(glu 48/48) q5k=(gemm 64/64, glu 14/14) q6k=(gemm 14/14) iq4xs=(glu 16/16)`.
* Off arm (`GGML_CUDA_MMB_ROUTED=0`): no `MMB_ROUTED_EXACT_CENSUS` line.

Logs: `r692-routed-kquant-qwen4q4ks-census{,-off}.log`, `...qwen4q4km-census.log`,
`...qwen4q4km-halo-census.log`.

### Batched bench (`llama-batched-bench -npl 1,4,8`, Qwen4 UD-Q4_K_S, fingon, `-b 2048 -ub 512 -c 20480 -npp 512,2048 -ntg 32`)

`S_PP` off→on 512/B1 1086→1094 (+0.7 %), B4 3563→3669 (+3.0 %), B8 3915→3935 (+0.5 %); 2048/B1 3433→3551
(+3.5 %), B4 3929→4029 (+2.5 %), B8 3938→4067 (+3.3 %).  `S_TG` unchanged within noise in every row.  Log:
`r692-routed-kquant-qwen4q4ks-batched-bench.log`.

## Timing (interleaved rounds, one job at a time, `-r 1`, warmup discarded, q8_0 KV, ub 512)

Off arm = `GGML_CUDA_MMB_TYPES=iq4_nl,iq3_s,iq4_xs,iq3_xxs,q8_0,q5_1,q3_k,q4_0,q4_1,q5_0,mxfp4,nvfp4,iq2_s,iq2_xs,iq2_xxs`
(keeps the existing exact IQ/Q8 paths, disables only the new routed k-quants).

### fingon — Qwen4 UD-Q4_K_S (gfx1100)

| test | off (3 rounds) | on (3 rounds) | delta |
|---|---:|---:|---:|
| pp512 | 2936.6 / 2950.5 / 2993.0 | 2969.3 / 2977.0 / 3017.7 | **+0.8..+1.1 %** |
| pp2048 | 3703.7 / 3705.8 / 3822.3 | 3746.8 / 3782.2 / 3890.4 | **+1.2..+2.1 %** |
| pp4096 | 3951.2 / 4028.1 / 4000.6 | 4025.9 / 4096.1 / 4096.3 | **+1.7..+2.4 %** |
| tg128 | 130.92 / 130.97 / 131.22 | 130.70 / 130.91 / 131.26 | flat |

### halo — Qwen4 UD-Q4_K_M (gfx1151)

| test | off (3 rounds) | on (3 rounds) | delta |
|---|---:|---:|---:|
| pp512 | 906.2 / 935.2 / 978.2 | 919.0 / 961.1 / 986.7 | **+0.9..+2.8 %** |
| pp2048 | 1487.2 / 1518.0 / 1526.2 | 1494.6 / 1507.9 / 1534.7 | **+0.5..+0.6 %** (one −0.7 %) |
| pp4096 | 1633.0 / 1630.9 / 1646.1 | 1615.7 / 1629.2 / 1643.6 | **−1.0..−0.1 %** (neutral/slightly negative) |

Raw logs: `r692-routed-kquant-qwen4q4ks-bench3.log` (and the earlier 2-round `...bench.log`),
`r692-routed-kquant-qwen4q4km-halo-bench3.log` (and `...bench.log`).  The gfx1100 gain is consistent
(+1..2 % prefill, decode untouched); gfx1151 is a small pp512/pp2048 win and neutral-to-−1 % on the pp4096
big-tile path, where stock routed-compact MMQ is already strong.  No benchmark was run in parallel.

## Gates / restore

* `scripts/check-shlib-symbols.sh` 16/16 on both boxes (experimental build).
* GPU kernel journals clean on both boxes during the KLD gates (`check-gpu-faults.sh` via the gate).
* Both boxes restored to clean r692 `e0e7ee1df` and rebuilt after the experiments; the patch applies cleanly
  to clean r692 and was verified on both boxes.

## Residuals / findings

* **Q4_K_XL not separately timed**; its routed tensors are the same Q4_K/Q5_K/Q6_K kernel instantiations as
  Q4_K_M (Q6_K count 24 down layers), so coverage is structural, not a missing kernel.
* **gfx1151 big-tile path** (pp4096) reads −0.1..−1.0 % vs stock routed-compact MMQ; pp512/pp2048 win.  If this
  is promoted to default-on, tune the gfx1151 big-tile k-quant descriptor/GLU split or keep the flat result
  recorded; the exact IQ/Q2_0 routed path on gfx1151 is unaffected.
* `IQ1_M` remains uncovered on both arches (stock MMQ), as before.  No RDNA4 behaviour changed (the patch is
  inside the `WTYPE >= 9` gfx11 routed harness; RDNA4 still declines routed MMB).
* No new environment variable / option / block / TODO; the kill switches are the existing
  `GGML_CUDA_MMB_ROUTED=0` and `GGML_CUDA_MMB_TYPES`.
