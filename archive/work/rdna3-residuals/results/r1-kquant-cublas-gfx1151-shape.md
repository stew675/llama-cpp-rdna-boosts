# R1 — gfx1151 dense-Q4_K/Q6_K hipBLASLt route: shape-scoped predicate (2026-12-31)

Release tree `1174918da9fd52e1664c9b64548d4e37985e3d44` (`v20-96585a55b-r707`), halo build
`b13762-41c967993` (gfx1151, ROCm 10.2), fingon source check on `1174918d` (gfx1100).  Pins:
`HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load`; **`ROCBLAS_USE_HIPBLASLT=0` is not set on the route
arms** because the route explicitly stands down when hipBLASLt is disabled — the off arm is the route's
existing kill switch `GGML_CUDA_RDNA4_CUBLAS_KQUANT=0`, so both arms use the same ROCBLAS library.
`llama-bench -n 0 -r 2` (no generation, exclusive, warm-up runs before the interleaved arms; halo is clock
sensitive and was warmed to ~2500 MHz).

## Question / result

**Answer: yes — a stable predicate exists on gfx1151: the route wins if and only if `K % 1024 == 512`
(an odd number of 512-element K chunks) on a dense Q4_K/Q6_K GEMM at `ne11 >= 1536`.  Scope it to
RDNA3_5 (`gfx1151`) only: gfx1100 must keep the route off (the parent campaign's blanket RDNA3 port lost
−7.4 % / −7.0 % on Glimmer there).**

Candidate patch: `patches/2026-12-31-r1-kquant-cublas-gfx1151-shape.diff`, sha256
`01c0e8f283d53f7933c5487fbe106166bf0ba733dd65cc412a3103601cdaec02`.  It extends
`ggml_cuda_should_use_mmq()` with the tensor `(ne0, ne1)` shape so one predicate can decide the route,
adds `ggml_cuda_rdna3_5_kquant_cublas_shape(ne0, ne11)` (`ne11 >= 1536 && ne0 > 0 && (ne0 % 1024) == 512`),
admits the RDNA3_5 route only through it, and keeps the `mm.cu` BF16 compute-type choice on the same
predicate.  `mmb.cu` passes `K, M` to `ggml_cuda_should_use_mmq()` so the dense exact INT8-WMMA path and the
route agree.  No new env var / option / define.

## Why that predicate: the shape census

The route fires only on dense (`n_experts == 0`) Q4_K/Q6_K GEMMs at `ne11 >= 1536`.  Route log on halo at
`-ub 2048` (prompt ~1800 tokens; N recorded from the graph):

| model (halo) | type | K (`src0->ne[0]`) | M (`src0->ne[1]`) | calls | route residue |
|---|---:|---:|---:|---:|---|
| Glimmer 30B Q4_K_XL | Q4_K | 6656 | 19968 | 102 | `512 mod 1024` **win** |
| Glimmer 30B Q4_K_XL | Q4_K | 19968 | 6656 | 51 | `512 mod 1024` **win** |
| Glimmer 30B Q4_K_XL | Q4_K | 6656 | 4096 | 103 | `512 mod 1024` **win** |
| Glimmer 30B Q4_K_XL | Q4_K | 6656 | 256 | 104 | `512 mod 1024` **win** |
| Glimmer 30B Q4_K_XL | Q4_K | 4096 | 6656 | 51 | `0 mod 1024` **loss** |
| Qwen4 GSQ-RCO-IQ3_S | Q4_K | 2048 | 12288 | 4 | `0 mod 1024` **loss** |
| Qwen4 GSQ-RCO-IQ3_S | Q4_K | 2048 | 8192 | 2 | `0 mod 1024` **loss** |
| Qwen4 GSQ-RCO-IQ3_S | Q4_K | 4096 | 2048 | 6 | `0 mod 1024` **loss** |
| Qwen4 GSQ-RCO-IQ3_S | Q6_K | 2048 | 12288 / 8192 | 4 | `0 mod 1024` **loss** |
| Qwen4 GSQ-RCO-IQ3_S | Q6_K | 4096 | 2048 | 9 | `0 mod 1024` **loss** |
| Flash-Next GSQ-IQ3_XXS | Q4_K/Q6_K | 2560 | 10240, 6144, 640, 512 | many | `512 mod 1024` **win** |
| Flash-Next GSQ-IQ3_XXS | Q4_K/Q6_K | 6144 | 2560 | shared down | `0 mod 1024` **neutral/loss** |

`K % 1024 == 512` selects every measured winning class and excludes every measured losing class across all
three packs.  A threshold on `M` does not work (Glimmer wins at `M=256` and loses at `M=6656`); a threshold
on `K` alone does not keep Flash-Next's `K=2560` win (`K > 4096` is neutral on Flash-Next, `K <= 4096`
recovers its +0.6..+1.1 %); the only separator is the `K` residue.  The predicate is applied only on
RDNA3_5, so gfx1100 is unchanged by construction.

## Timing (halo, `-b 2048 -ub 2048`, `-p 2048,4096 -n 0 -r 2`, interleaved off/candidate rounds)

| model | arm | pp2048 t/s | pp4096 t/s |
|---|---|---:|---:|
| Glimmer 1.5 30B Q4_K_XL | off (`..._KQUANT=0`) | 472.38 / 470.33 | 460.29 / 458.61 |
| Glimmer 1.5 30B Q4_K_XL | candidate | **544.43 / 544.02** | **526.42 / 524.68** |
| | delta | **+15.4 %** | **+14.4 %** |
| Qwen4 GSQ-RCO-IQ3_S | off | 1450.07 / 1457.70 | 1611.38 / 1608.33 |
| Qwen4 GSQ-RCO-IQ3_S | candidate | 1454.48 / 1446.49 | 1608.94 / 1600.21 |
| | delta | neutral (no predicate match) | neutral (no predicate match) |
| Flash-Next GSQ-IQ3_XXS | off (`-ot per_layer_token_embd.*=CPU`) | 857.69 / 859.56 | 917.42 / 916.85 |
| Flash-Next GSQ-IQ3_XXS | candidate | 863.84 / 863.48 | **927.37 / 927.71** |
| | delta | +0.6 % (pp2048 spread ±25) | **+1.1 %** |

Context for the predicate (same box/command): the blanket RDNA3 arm (`GGML_CUDA_RDNA4_CUBLAS_KQUANT=1`,
all K) read Glimmer **537.7 / 518.6** t/s (so the `K=4096` class cost Glimmer ~1.4 %), Qwen4
**1430.6 / 1586.7** t/s (−1.2 % pp4096 vs off 1605.3), Flash-Next **919.3 / 921.6** t/s; on Flash-Next the
`K <= 4096` arm read 925.2 / 922.0 t/s while the `K > 4096` arm read 921.2 / 916.4 t/s, localising its win to
the `K=2560` shapes.  The candidate keeps Glimmer's win, removes its `K=4096` loss, recovers Flash-Next's
`K=2560` win and leaves Qwen4 untouched.

## Oracle evidence (halo)

* **Prefill-logit family switch** (`gate-prefill-logits.sh --record --ab
  "GGML_CUDA_RDNA4_CUBLAS_KQUANT=0" --family-switch --model Glimmer --ctx 2048 --chunks 3 --ub 2048
  --kv q8_0`): base PPL 7.8227; candidate **mean KLD 0.000453 / same-top-p 99.055 %** (absolute limits
  0.005 / 98.0 %); same-kernel control (ub 2048 vs ub 256 on the off arm) **0.000000 / 100.000 %**.  PASS.
* **Same-seed greedy text** (long prompt 180× `"The quick brown fox jumps over the lazy dog. "`, sha256
  `6577f6a501d7ca369500d0ee02413f7db6fd2fa2262a84cfa8cc85346b3dd3e2`, `-b 2048 -ub 2048 -c 4096 -n 16
  --seed 42 --temp 0`, no `-lv`): off == candidate on all three packs —
  Glimmer `78 chars sha=6a26fb7118ca`; Qwen4 `88 chars sha=bfe9cbd8d06c`; Flash-Next `87 chars
  sha=62338d35b583`.
* **Width probe** (`test-logits-width-probe`, Glimmer, `P=2048 ubatch=2048 RS=0 KV=q8_0`, text 2601 tokens):
  both `flat` and `boundary` arms **PASS worst maxdiff 0** (route fires in the prefill; decode widths 1..8
  stay bit-identical).
* **Op matrix** (`test-backend-ops -o MUL_MAT`, halo candidate build): **4132/4132 PASS**, rc 0.
* **Second device / multi-device arm:** `halo` serves one gfx1151 (APU), so a 2-device split cannot be run
  here; this is the same hardware bound as R7a.  The candidate's predicate is RDNA3_5-only and its
  `ggml_cuda_should_use_mmq()` signature change compiles cleanly; gfx1100's route is byte-equivalent to r707
  (the RDNA4 predicate and the RDNA3_5 shape guard are the only branches).

## Decision / status

**Candidate validated on gfx1151, NOT folded.**  The predicate is a numeric-family switch (dequant + BF16
hipBLASLt vs exact dense MMB INT8-WMMA), so its KLD/text oracle is recorded above; the patch touches
`mmq.cu`/`mm.cuh`/`mm.cu`/`mmb.cu`/`ggml-cuda-try-fuse.cu` (block `0006`/`0012` ownership) and is the
maintainer's fold decision.  Nothing was applied to the delivery, no block/env/option/TODO was taken.
