# The grid-stall pad's arch default — measured record (contributor PR #397, r413)

`ggml_cuda_grid_stall_pad()` works around the **gfx1201** dispatch stall: a launch whose block count is a multiple
of 256, or whose work-item count is a multiple of 65536, waits ~6-11 us before it runs
(`archive/work/rdna4-grid-stall-pad/`, ROCm/legacy-rocm-build#6689, ROCm/TheRock#8634).  The delivery has padded
six launch sites since r226/r277 and its switch (`GGML_CUDA_GRID_STALL_PAD`) was **on for every HIP arch**.

`@briansp2020` sent one patch (PR #397) with the observation that on gfx1100 the stall does not show and the extra
block can cost a tail round instead.  This file is the delivery's own re-measurement on the r412 tree (`81a22ceb7`,
tree `6621312e`, ROCm 10.2.0), which is the number of record for the r413 default; the PR's own numbers were taken
on r380 + their gemma4 series and are quoted only where they are compared.

## What was measured, and where

| box | device | arm |
|---|---|---|
| this box (`soar`) | gfx1201, 3x R9700 | the default's non-regression: gate 23, coherence, old-vs-new binary A/B, `rocprofv3` |
| `fingon` | gfx1100, 1x RX 7900 XTX | the change's claim: pad on (=1, today's default) vs off (=0, the new default there) |
| `halo` | gfx1151, Strix Halo | the gap the PR flagged as unmeasured ("we don't have an RDNA3.5 part") |

Every arm is the same build of the r412 tree with the decision **forced by the switch**, so B = the new default
exactly, and the two arms differ in nothing else.  `ROCBLAS_USE_HIPBLASLT=0` on both arms (`INVARIANTS.md`, §44);
no benchmark ran in parallel with anything else.

## The mechanism (`rocprofv3 --kernel-trace`, gfx1100, same build)

A 5-token prompt + 8 decode tokens, gemma-4-26B-A4B-QAT UD-Q4_K_XL.  The launch the pad changes:

| kernel | grid | pad off | pad on |
|---|---:|---:|---:|
| `mul_mat_vec_q_ksplit<…,1,…>` (single warp, 32 threads) | 196 608 -> 196 640 blocks, 175 launches | **18.62 us** | **20.95 us** |

+2.33 us per launch over 175 launches is ~0.41 ms of a 13-token run, which is the ~0.5 % the end-to-end arm reads on
a dense model.  The 6144-block launch the contributor traced (`rms_norm_mul_rope_f32_qk_pair`, block `0011`) is
**not** a pad site: it takes 4.88 us on gfx1100 and **3.30 us on gfx1201**, so there is no missing workaround there
(a multiple-of-256 grid does not stall that kernel on this tree).

## gfx1100 (`fingon`), r412 tree — `llama-bench -fa 1 -ub 512 -p 512 -n 128 -r 5 -t 8`, 3 rounds, arm order rotated

| model | pad on (=1, the pre-r413 default) | pad off (=0, the r413 default here) |
|---|---|---|
| gemma-4-26B-A4B-QAT UD-Q4_K_XL tg128 | 167.82 / 169.50 / 169.51 | **170.76 / 170.91 / 170.59** (+0.7-1.0 %) |
| Qwen3.8-27B NVFP4-Q8_0 tg128 | 37.075 / 37.046 / 37.053 | **37.257 / 37.132 / 37.307** (+0.5 %) |
| gemma-4-26B-A4B-QAT pp512 | 4413.6 / 4406.5 / 4397.2 | 4422.2 / 4416.7 / 4403.8 (flat) |
| Qwen3.8-27B NVFP4 pp512 | 1193.9 / 1196.3 / 1196.3 | 1197.0 / 1196.1 / 1196.9 (flat) |

The contributor's +2.2 % on their r380 + #396 + gemma QAT shape does **not** reproduce at that size here (their
baseline predates the delivery's own #396 integration and uses a different gemma quant).  Direction and mechanism
do; the delivery records its own magnitude.

## gfx1151 (`halo`), r412 tree — same arms

| model | pad on | pad off |
|---|---|---|
| gemma-4-12B Q8_0 tg128 | 15.7768 / 15.7749 / 15.7707 | 15.7724 / 15.7752 / 15.7705 |
| gemma-4-12B Q8_0 pp512 | 1305.0 / 1279.4 / 1283.8 | 1294.9 / 1284.5 / 1280.2 |
| Qwen3.8-27B NVFP4-Q8_0 tg128 | 11.2953 / 11.2991 / 11.2971 | 11.2973 / 11.3005 / 11.2975 |

**Neutral.**  At 11-16 t/s decode this box is bound elsewhere, so the arm cannot resolve a small per-launch cost
either way; what it does establish is that there is no stall *benefit* to lose, i.e. defaulting the pad off here is
not a regression in any arm the delivery can run.  A box that turns out to need it sets `GGML_CUDA_GRID_STALL_PAD=1`.

## gfx1201 (this box): the default is unchanged, and the arch test is free

Old binary (r412, no arch test) vs new (r413 amendment), **both padding** (the default is pad on RDNA4):

| arm | old | new |
|---|---|---|
| 27B Q8_0 tg128 | 20.573 / 20.583 / 20.580 | 20.583 / 20.586 / 20.599 |
| gemma-4-26B-A4B Q8_0 tg128 | 102.16 / 102.05 / 102.08 | 101.99 / 102.15 / 102.07 |
| pp512, both models | within noise | within noise |

The arch test sits after the shape test exactly as the PR proposed, so a launch that never pads reads no device —
which is why there is nothing to see here.

## Exactness

Same-seed greedy text (`--seed 42 --temp 0`, no `-lv`), pad on vs off, one build:

| arm | text |
|---|---|
| gfx1100, gemma-4-26B-A4B-QAT UD-Q4_K_XL, short prompt / `prompts/prose-rdna-boosts.txt` | `149 f6d00647c9c7` / `424 6c2dbd85c4ee` — identical |
| gfx1151, gemma-4-12B Q8_0, same two prompts | `117 ec73cb8199b1` / `436 b1a4d73f5e61` — identical |
| gfx1201, `gate-grid-stall-pad.sh` (dense 1-device, `-sm tensor` 3-device, MoE `-ncmoe`; 32 tokens each) | identical in both arms, `GET_ROWS`/`MUL_MAT_ID` oracles match the CPU reference, journal clean |
| gfx1201, coherence anchor (Qwen3.5-4B-Q8_0, 1 GPU) | `1c5d32ac537d` (= r412) |

No GPU faults in any arm (`scripts/check-gpu-faults.sh`, journal scoped to each gate run).

## On the r413 build, `unset` IS the off arm (gfx1100, 3 rotated rounds)

The A/B above used one build with the switch forced.  The cut build was then checked the other way round — the
shipped default (`unset`) against an explicit `=0`, same binary:

| model | `unset` (shipped default) | `=0` |
|---|---|---|
| gemma-4-26B-A4B-QAT UD-Q4_K_XL tg128 | 169.62 / 170.64 / 170.59 | 169.08 / 170.11 / 170.88 |
| Qwen3.8-27B NVFP4-Q8_0 tg128 | 37.305 / 37.310 / 37.309 | 37.321 / 37.324 / 37.169 |
| pp512, both | 4415.4 / 4407.1 / 4413.7 and 1195.0 / 1196.6 / 1196.9 | within noise |

The box drifts ~1 % between sessions (the first round of the earlier table read 167.8 on the pad arm and 169.5 two
rounds later), which is why the on/off delta is quoted from the rotated arms of ONE session and this table only
establishes the identity: **the shipped default behaves as `=0` on gfx1100**, and the gate's B0 arm proves the
census side (0 pad lines with the switch unset).
