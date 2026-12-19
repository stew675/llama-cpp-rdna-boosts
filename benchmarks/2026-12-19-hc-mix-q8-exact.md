# r567 — correctness audit A2: the Q8_0-up fused hc mixer is exact (bit-identical to the chain) and default ON

**Date** 2026-12-19.  **Boxes** gfx1201 (3× Radeon AI PRO R9700, Ryzen 9 9950X3D, 91 GiB RAM, ROCm 10.2.0),
gfx1100 (`fingon`, 1× RX 7900 XTX, ROCm 10.2.0) and gfx1151 (`halo`, 1× Strix Halo, ROCm 10.2.0).  **Tree**
`0808beb8a4b77cdc90955a557d5dc67ead85b4df` (derived tip `a4a57ac91`), `v20-c4b6890f8-r567`, blocks `0010` + `0012`
amended, all other blocks replayed strictly.

## 1. What A2 was and the record contradiction

Item **A2** of `archive/work/correctness-audit-2026-12-15/AUDIT.md` / `AUDIT-r542.md`: the default-on Q8_0-up fused
hyper-connection mixer (`LLAMA_FUSED_HC_MIX`) was its own arithmetic rather than the unfused chain's.  The
**0.0226 / 93.9 %** row is the **Q8_0-up fused mixer class** (`UD-Q4_K_XL` / `Qwen4-35B-A3B UD-Q4_K_XL`,
Q8_0 `hc_attn_down_inject` + Q8_0 `hc_attn_up`, low rank 256) at `llama-perplexity -c 512 -b 512 -ub 8 --chunks 64`
on gfx1100 (`PPL 7.1531` fused vs `7.1770` chain).  The **0.000000 / 100 %** "inject half" row in `GREEDY-PURITY.md`
§61 / `INVARIANTS.md` r309 is a **different class, arm and point**: the **BF16-hc class** (Flash-Next GSQ-IQ3_XXS,
BF16 hc weights/up, the BF16 mixer kernel family) at 20 × 512 wikitext on `-sm tensor`, where the two arms are
rounding-level and still flip a greedy near-tie.  The two numbers were never comparable — different hc weight class,
different up-weight type, different kernel family (Q8_0 `ksplit`/`rows8` vs BF16 `mmvf` replay) and different
point.  Both are now labelled in place; the Q8_0-up row is superseded by the exact path below, and the BF16 mixer
remains the rounding-level soft gate arm it has always been.  The audit snapshots `AUDIT.md` / `AUDIT-r542.md` are
dated records and were not rewritten.

## 2. Root causes

1. **Down / inject half.**  The chain runs one dense Q8_0 `MUL_MAT` (`build_lora_mm(w_down_inject, xn)`) through
   `mul_mat_vec_q_ksplit` with `calc_nwarps_weight(Q8_0, ncols<=8, arch, long_k = K >= 4096, small_m)`: **RDNA4 = 1**
   for the 8192/10240-column hc down (8 for short K), **RDNA3_5 = 2**, **RDNA3_0 = 8** (its Q8_0 `small_m` band starts
   at 2048 rows; low ranks are 256/320).  The old fused down kernel hardcoded 8 warps and its warp-then-shared
   reduction order, so lo and inject both moved.
2. **Up half.**  For Q8_0 low rank 256 (8 Q8 blocks/row) the chain's ksplit mapping is one warp with lane = 4·block +
   p, and the RDNA warp butterfly is xor 16, 8, 4 over the block bits then 2, 1 over p; the pre-A2 `rows8` expression
   already matched that for 8 blocks.  For low rank 320 (10 blocks/row, Flash-Next) the chain puts blocks 0..7 in
   warp 0 and blocks 8..9 in warp 1 lanes 0..7, and adds warp 1's per-lane partials before the butterfly:
   lane 4·a+p carries `x[a] = d[a] + (a < 2 ? d[8+a] : 0)` (and on RDNA3_0 with `small_m` the same order comes from the
   one-warp `q += 8` loop).  The old low-rank-320 rows kernel reduced with a reference-block chunk split that did not
   match that two-warp map.
3. **Collapse / v-quantize.**  The collapse was already non-contracted after r566/A3; `v = silu(lo/hc)` + Q8_1 is the
   chain's scale-then-silu-then-quantize arithmetic (the down-launch finisher, or `hc_mix_quant_v_exact`).

## 3. Exact implementation (blocks `0010` + `0012`)

* **Block `0010` (`ggml/src/ggml-cuda/hc-mix.cu`, `ggml/src/ggml.c`, `ggml/include/ggml.h`).**
  - The exact Q8_0 down/inject kernel `hc_mix_down_dots_exact<NT, NW, BPR>` is now shared by the Q8_0-up and
    Q6_K-up classes with the chain's per-arch `exact_nw` (RDNA4 long-K 1 / short-K 8, RDNA3_5 2, RDNA3_0 8).  It
    gains the optional per-group `y_v` finisher (one 32-row completion counter, one warp quantizes
    `silu(lo/hc)` for every token with `hc_mix_quant_v_exact`'s arithmetic) so the low-rank-320 / `QV=false`
    shapes do not pay a second launch, and templates `BPR = 320` beside `BPR = 256` (Flash-Next `hc_dim = 10240` vs
    Qwen4 `8192`) for the compile-time unrolled K loop.
  - `hc_mix_up_collapse_q8_rows8` becomes `hc_mix_up_collapse_q8_exact<NT, QV, Q6K, BPR>` (BPR 8/10): the Q8_0
    reduction builds `x[0..7]` with `x[a] = d[a] + d[8+a]` for a < 2 at BPR 10 and then the same
    `((x0+x4)+(x2+x6))+((x1+x5)+(x3+x7))` + two p-level xors; BPR 8 is the old expression unchanged.  The Q6_K
    arm is unchanged (one warp, `vec_dot_q6_K_q8_1[_vdr2]` selected per arch/build, `(d0+d2)+(d1+d3)`).
  - The new path is taken when the default Q8_0 fast shape is selected (`up_rows && fuse && down_mt`, hc 4,
    low rank 256/320, inject null or Q8_0).  The existing Q8_0 A/B knobs (`GGML_CUDA_HC_MIX_PREQ=0`,
    `_UP_PRELOAD=0`, `_UP_FUSE=0`, `_UP_ROWS=0`, `_DOWN_MT=0`) still select the previous kernels for A/B
    evidence; `LLAMA_FUSED_HC_MIX=0` is the chain fallback.  The up census adds `band320-rows-exact` for the
    exact low-rank-320 rows kernel.
  - Comments in `ggml.h` / `ggml.c` / `qwen4exp.cpp` updated to claim bit-identity only for the Q8_0-up and
    Q6_K-up fused mixers; the BF16 mixer stays the rounding-level family.
* **Block `0012` (`src/models/qwen4exp.cpp`).** Comment update only: build_hc_mix's admission comment now records
  that both Q8_0-up (A2) and Q6_K-up (A1) fused mixers replay the chain bit for bit, with `LLAMA_HC_MIX_Q6K=0`
  for the Q6_K pair and `LLAMA_FUSED_HC_MIX=0` for both.
* No block was added, renumbered or moved between ranges.  `check-block-closure.py` reads 0 (CLOSED);
  `validate-set.sh` PASS (strict 21/21 fresh tarball, tree match, closure 0, rung reconciliation 0 unexplained /
  0 new, block syntax 66 unchanged).

## 4. Exactness verification

Reaching points: Qwen4-35B-A3B **UD-Q4_K_XL** in-domain (`prompts/kld-corpus-35b-in-domain.txt`, base PPL 2.0112
layer / 2.0113 tensor, `--ctx 2048 --chunks 8 --ub 8` — the ub <= 8 point is required because the fused mixer only
serves nt <= 8; the r566 ub-2048 base never reaches it), Qwen4 **UD-Q4_K_M** (gfx1100) / **Q8_0** (gfx1151), and
Flash-Next **STEW675-IQ4_NL** (Q8_0 hc, low rank 320; wikitext `--ctx 512 --chunks 2 --ub 8`, base PPL 2.9821).
All runs pin `ROCBLAS_USE_HIPBLASLT=0` (STEW675 also `MOE_EXPERT_HEATMAP=load`).  Base arm is the true chain
(`LLAMA_FUSED_HC_MIX=0 LLAMA_FUSED_HC_COMBINE=0 LLAMA_FUSED_DSV4_HC_PRE=0 LLAMA_FUSED_DSV4_HC_POST=0`).

| class / model | split | point | pre-A2 default vs chain | r567 default vs chain | verdict |
|---|---|---|---:|---:|---|
| Qwen4 UD-Q4_K_XL (Q8_0 up, lowrank 256) | 2 dev `-sm layer` | ctx 2048, ch 8, ub 8 | 0.007951 / 97.214 % | **-0.000000 / 100.000 %** | **PASS** |
| Qwen4 UD-Q4_K_XL | 3 dev `-sm tensor` | ctx 2048, ch 8, ub 8 | 0.007472 / 97.617 % | **-0.000000 / 100.000 %** | **PASS** |
| Flash-Next STEW675-IQ4_NL (Q8_0 up, lowrank 320) | 3 dev `-sm layer` | ctx 512, ch 2, ub 8 | — | **-0.000000 / 100.000 %** | **PASS** |
| Qwen4 UD-Q4_K_M (gfx1100 `fingon`) | 1 dev layer | in-domain ctx 2048, ch 2, ub 8 | — | **-0.000000 / 100.000 %** | **PASS** |
| Qwen4 Q8_0 (gfx1151 `halo`) | 1 dev layer | in-domain ctx 2048, ch 2, ub 8 | — | **0.000000 / 100.000 %** | **PASS** |

Greedy 256-token text (`Write a short paragraph about the Eiffel Tower.`, seed 42, temp 0, no `-lv`): Qwen4
UD-Q4_K_XL layer default == chain **1108 `9cf3ea554a81`** (pre-A2 default `1019 a5a711bf8bbd`), tensor default ==
chain **971 `ddf47480161c`** (pre-A2 `927 b0ff1b1b318a`); STEW675-IQ4_NL layer **436 `01e567764365`** (pre-A2 mix
was `438 f346d80be400` against the same chain `436 01e567764365`), tensor **438 `f346d80be400`** (chain text on
that split); remotes: `fingon` Q4_K_M **922 `29c25dbc361b`** default == chain, `halo` Q8_0 **1026
`4166b4906a48`** default == chain.

Oracles and censuses: `test-backend-ops -o HC_MIX -o HC_COMBINE_MIX` **23/23** per backend on gfx1201, gfx1100 and
gfx1151; `test-logits-width-probe` Qwen4 UD-Q4_K_XL `prompts/prose-rdna-boosts.txt` `P=1024 ub=512` flat +
boundary **PASS maxdiff 0**; `GGML_CUDA_HC_UP_CENSUS=1` reads `lowrank256-rows8 ... qv=1 w_up=q8_0` on Qwen4 and
`band320-rows-exact ... qv=0 w_up=q8_0` on STEW675 (the low-rank-320 path quantizes `v` once per 32-row group in
the exact down launch's finisher, no extra launch), `GGML_CUDA_HC_UP_PRELOAD=0` still reads
`silu-dot-generic` (256) / `band320-unfused` (320).  Canonical `gate-prefill-logits.sh` **0.000017 / 99.922 %**.
`gate-hc-fusions.sh` PASS on STEW675 both split states, with `mix_op` now a **HARD** arm on the exact Q8_0/Q6_K
fused-mixer classes (it stays soft only for the BF16 mixer family) and anchors re-derived together:
`fusedmixer/local` chain and every mix/combine/DSV4 arm **436 `01e567764365`**; `fusedmixer/meta` all **438
`f346d80be400`**; post+rms census non-vacuous.  `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK;
`check-gpu-faults.sh` clean; whole-set `all` build rc 0.

## 5. Performance (`--lazy-mode off`, interleaved, never parallel)

Local gfx1201 (3× R9700), `llama-bench -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 --lazy-mode off`, old-divergent r566 vs
exact r567, A B B A, `-r 2`:

| model / layout | arm | pp512 | pp2048 | tg64 |
|---|---:|---:|---:|---:|
| Qwen4 UD-Q4_K_XL, 2 dev `-sm layer` | old-divergent r566 | 4391.64 / 4360.30 | 4443.62 / 4448.96 | 76.17 / 76.09 |
| same | exact r567 | 4374.15 / 4302.58 | 4467.67 / 4446.28 | 75.33 / 75.28 |
| Qwen4 UD-Q4_K_XL, 3 dev `-sm tensor` | old-divergent r566 | 4100.76 / 4155.98 | 3949.51 / 3917.12 | 101.63 / 101.85 |
| same | exact r567 | 4118.92 / 4151.96 | 3970.39 / 3947.18 | 100.48 / 100.97 |
| Flash-Next STEW675-IQ4_NL, 3 dev `-sm layer` | old-divergent r566 | 2546.12 / 2534.37 | — | 46.10 / 46.26 |
| same | exact r567 | 2555.53 / 2552.39 | — | 46.57 / 46.93 |

Exactness costs **~1.0-1.1 % decode** on Qwen4 Q8_0-up (prefill flat/noisy) and is **+0.5 % prefill / +1.2 % decode**
on STEW675 low-rank-320 (the BPR 320 compile-time K loop + the down-launch `y_v` finisher recover the old rows
kernel's speed).  Remotes (`llama-bench -p 128 -n 64 -r 2 --lazy-mode off`, interleaved):

| box / model | arm | pp128 | tg64 |
|---|---:|---:|---:|
| gfx1100 `fingon`, Qwen4 UD-Q4_K_M | old-divergent | 1623.56 / 1789.65 | 131.44 / 134.22 |
| same | exact r567 | 1696.15 / 1776.35 | 134.38 / 134.15 |
| gfx1151 `halo`, Qwen4 Q8_0 | old-divergent | 859.95 / 856.23 | 49.30 / 49.30 |
| same | exact r567 | 880.14 / 866.44 | 47.17 / 47.12 |

gfx1100 is flat/slightly better; gfx1151 pays **-4.4 % decode** (prefill +1.7 %), the same class of iGPU exact-spread
cost A1 recorded for the Q6_K mixer (-4.2 %) — the chain's RDNA3_5 `nwarps=2` Q8_0 association is two warps where the
old divergent kernel used 8.  Reported honestly, not hidden.

## Reproduce

```bash
# Qwen4 UD-Q4_K_XL in-domain, ub 8 (the fused mixer serves nt <= 8)
./scripts/gate-prefill-logits.sh --record \
  --base ~/gate-a2-local/bases/qwen4-q4kxl-indomain-ctx2048-ub8-dev01-layer.kld \
  --model /llm/models/Qwen4/35B-A3B/Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --corpus prompts/kld-corpus-35b-in-domain.txt --ctx 2048 --chunks 8 --ub 8 \
  --device 0,1 --sm layer --pin "ROCBLAS_USE_HIPBLASLT=0" \
  --ab "LLAMA_FUSED_HC_MIX=0 LLAMA_FUSED_HC_COMBINE=0 LLAMA_FUSED_DSV4_HC_PRE=0 LLAMA_FUSED_DSV4_HC_POST=0"
./scripts/gate-prefill-logits.sh --base ~/gate-a2-local/bases/qwen4-q4kxl-indomain-ctx2048-ub8-dev01-layer.kld \
  --model /llm/models/Qwen4/35B-A3B/Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --corpus prompts/kld-corpus-35b-in-domain.txt --ctx 2048 --chunks 8 --ub 8 \
  --device 0,1 --sm layer --pin "ROCBLAS_USE_HIPBLASLT=0"
# STEW675 low-rank-320 point
./scripts/gate-prefill-logits.sh --base ~/gate-a2-local/bases/stew675-iq4nl-wiki-ch2-ub8-dev012-layer.kld \
  --model /llm/models/Qwen3.8/Flash-Next/STEW675-IQ4_NL/Qwen3.8-Flash-Next-MTP4-IQ4_NL-00001-of-00002.gguf \
  --corpus /llm/models/wikitext-2-raw/wiki.test.raw --ctx 512 --chunks 2 --ub 8 \
  --device 0,1,2 --sm layer --pin "ROCBLAS_USE_HIPBLASLT=0,MOE_EXPERT_HEATMAP=load"
# gate and op oracles
HIP_VISIBLE_DEVICES=0,1,2 EXTRA_ARGS="-ngl 99 -fa on -sm tensor" ./scripts/gate-hc-fusions.sh
HIP_VISIBLE_DEVICES=0 ./build/bin/test-backend-ops -o DSV4_HC_PRE -o DSV4_HC_POST
```

Record: `INVARIANTS.md` r567; `DIAGNOSTIC.md` §7.4/§59; `ENVIRONMENT.md` §7.4/§59; `GREEDY-PURITY.md` §61/§123;
`patches/README.md` 261219.001; `WORKLOG.md` 261219.001;
`archive/work/correctness-audit-2026-12-15/RESOLUTION-A2.md`.  Raw logs `~/gate-a2-local/` (local) and
`~/gate529/logs-a1/a2-*` / `~/gate529/bases-a2/` (remotes).
