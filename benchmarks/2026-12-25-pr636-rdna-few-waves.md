# PR #636 — RDNA few-waves matmul occupancy (r633)

Contributor PR #636 (`@Radu0120`, base r628): compile the 9..16-column few-row MMQ WMMA kernel (and, on
RDNA3_0, the 1..8-column Q4_K MMVQ kernel) for fewer waves per SIMD / more VGPRs. Codegen only, bit-identical.

## Assessment and scope

The submitted patches applied cleanly to r632. The few-row WMMA occupancy limit (9 waves for Q4_K/Q5_K/IQ4_NL,
6 for Q6_K) wins on **all three** validated RDNA arches; the Q4_K MMVQ 6-wave arm is RDNA3_0-only (the 4-row
verify rule and rows-per-block=2 it pairs with are RDNA3_0's). Enabling the MMVQ arm on gfx1151/gfx1201 as-is
regressed W=1..8 by 2-8 %, and the submission's `MMVQ_PARAMETERS_RDNA3_0` hardcode broke gfx1201 width purity
when naively broadened; the shipped form uses the active device table and keeps that arm RDNA3_0-only.

## Measurements (Glimmer-1.5 30B Q4_K_XL, llama-bench -p list, q8_0 KV, fa on, 1 GPU)

`llama-bench -p 1,2,4,6,8,9,12,16 -n 0 -r 5`, on / off (t/s):

| arch | pp1 | pp2 | pp4 | pp6 | pp8 | pp9 | pp12 | pp16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gfx1201 on | 35.66 | 66.85 | 119.97 | 158.62 | 176.88 | 247.96 | 325.49 | 418.40 |
| gfx1201 off | 35.51 | 66.84 | 119.96 | 158.23 | 177.34 | 215.29 | 283.18 | 364.76 |
| gfx1151 on | 13.91 | 27.51 | 51.29 | 64.85 | 69.63 | 110.76 | 146.53 | 193.38 |
| gfx1151 off | 13.90 | 27.51 | 51.24 | 64.88 | 69.53 | 97.30 | 128.88 | 170.18 |
| gfx1100 on | 44.70 | 87.82 | 165.33 | 227.69 | 273.09 | 278.97 | 368.40 | 489.38 |
| gfx1100 off | 44.13 | 84.91 | 160.24 | 210.61 | 246.43 | 239.40 | 319.54 | 424.58 |

gfx1100 is the only arch where the MMVQ arm also runs (W=1..8): +3.4 / +3.2 / +8.1 / +10.8 % at pp2/4/6/8.
gfx1201/gfx1151 are flat at W=1..8 (WMMA starts at 9 columns) and +13.6 .. +15.2 % at pp9/12/16.

Other weight types (gfx1201, 27B models, pp9/16 on vs off): Q5_K_M 186/199 vs 181/184 and 315/328 vs 308/311;
Q6_K 172/174 vs 162/169 and 288/298 vs 286/293; IQ4_NL 199/207 vs 198/203 and 347/360 vs 351/345. gfx1151:
Q6_K 9B 243/431 vs 232/413; Q5_K_M 35B-A3B 212/348 vs 210/340.

## Exactness

- `test-logits-width-probe` P=4096 ub=512 KV=iq4_nl: PASS, all `maxdiff_vs_W8=0`, and every `arm=` hash
  identical on/off on gfx1100, gfx1151 and gfx1201.
- `test-backend-ops test -o MUL_MAT` q4_K 174/174, q5_K 116/116, q6_K 96/96, iq4_nl 98/98 in both arms on all
  three arches.
- Glimmer 1.5 30B Q4_K_XL + DFlash2 (`--spec-type draft-dflash2 --spec-draft-n-max 15`, greedy seed 42, 96
  tokens): `918 chars sha=9c7d38614880`, acceptance `1.00000 (89/89)`, mean len 15.83, identical on/off on all
  three arches.
- Reaching prefill-logit A/B vs `GGML_CUDA_RDNA_FEW_WAVES=0` at `--ctx 64 --chunks 4 --ub 16` (Glimmer):
  mean KLD `0.000000` / same-top-p `100.000 %` (base PPL 10.5448). Canonical gate `0.000000 / 100.000 %`.

## Oracle

Gate 80 `scripts/gate-rdna-few-waves.sh` (census default vs kill switch, op matrix, width probe, DFlash text,
GPU journal); presence-only census `GGML_CUDA_RDNA_FEW_WAVES_LOG=1`; kill switch `GGML_CUDA_RDNA_FEW_WAVES=0`.
