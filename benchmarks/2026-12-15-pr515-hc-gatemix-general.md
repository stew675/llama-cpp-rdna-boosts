# PR #515 — generalized `hc_gate_mix` (exact RDNA4 IQ4_NL/Q8_0 default-on, BF16 opt-in, RDNA3/3.5 default at mmb_min_t)

Date: 2026-12-15.  Tree: folded into block `0012` (r536).  Hardware: gfx1201 (3x R9700, ROCm 10.2),
gfx1151 (`halo`), gfx1100 (`fingon`).  Base that each arm is compared with: the same build with
`LLAMA_HC_GATEMIX=0` (the unfused chain).

## RDNA4 (gfx1201, ROCm 10.2)

| point | arm | mean KLD | same-top-p | result |
|---|---|---:|---:|---|
| Flash-Next IQ4_NL, 3 dev `-sm layer -ncmoe 16`, ctx512/ch4 | default mode=1 vs mode=0 | **-0.000000** | **100.000 %** | PASS (exact i8, `i8_exact=95`) |
| Qwen4 UD-Q4_K_XL, 3 dev `-sm tensor`, ctx512/ch4 | default mode=1 vs mode=0 | **0.000001** | **100.000 %** | PASS (exact i8) |
| Flash-Next GSQ-RCO-IQ3_S, 3 dev `-sm layer -ncmoe 8`, ctx512/ch2 | mode=2 BF16 vs mode=0, shipping HLT=1 | 0.022542 | 94.706 % | FAIL (expected; BF16 stays opt-in) |
| same, pin `ROCBLAS_USE_HIPBLASLT=0,MOE_EXPERT_HEATMAP=load` | mode=2 BF16 vs mode=0 | **0.000000** | **100.000 %** | PASS (the BF16 dense-WMMA chain) |

RDNA4 default text on the legacy-firing point (`Flash-Next IQ4_NL -c 8192 -ub 2048`): r535 default
`83 chars sha=894070e522f7` (legacy BF16 epilogue, differed from mode 0 `82 chars sha=7a8734a9f1a6`);
r536 default == mode 0 `82 chars sha=7a8734a9f1a6` (95 calls/device, all `i8_exact`).

## RDNA3/RDNA3_5 (generalized at `mmb_min_t()` = 512; min_t is NOT lowered there)

| arch | point | text (mode 0 == mode 2/default) | KLD mode 2 vs mode 0 | llama-bench pp2048 mode 0 -> mode 2 |
|---|---|---|---:|---:|
| gfx1151 (`halo`, UD-Q4_K_M) | ctx512/ch4 | — | **0.000001 / 100.000 %** | **1962.55 -> 2030.89 t/s (+3.5 %)** |
| gfx1100 (`fingon`, UD-IQ4_NL `-ncmoe 40`) | ctx512/ch2 | `96 chars sha=711e2772efd3` (greedy `-ub 2048`) | **-0.000002 / 100.000 %** | **4053.80 -> 4123.56 t/s (+1.7 %)** |
| gfx1151 | greedy `-ub 2048` | `94 chars sha=6eb2f35ba14d` | — | — |

Why not 256 on gfx11: no exact INT8 path there (`i8_exact=0`); lowering to 256 replaces stock exact MMQ in
`[256, 512)` with the BF16 approximation.  Measured on gfx1100 Qwen4 UD-IQ4_NL at T=389: mode 0
`852 chars sha=2f5ad6a382fe` -> mode 2 `840 chars sha=cc39f79e3153`.

## Ops / cross-arch

`test-backend-ops -o DSV4_HC_PRE`: **24/24** in default, `=0` and `=2` on gfx1201, gfx1151 and gfx1100.
RDNA4 default fires the 4 IQ4_NL/Q8_0 cases (`i8_exact=4`) and leaves the 2 BF16 cases unfused; mode 2 fires
all 6; gfx11 mode 2 fires all 6 with `i8_exact=0`.  Census example:
`hc_gate_mix: dev=0 mode=1 calls=102 (bf16_xn=0, f32_xn_2d=102, f32_xn_3d=0, i8_exact=102) wtype=(iq4_nl=102, q8_0=0, bf16=0)`.
