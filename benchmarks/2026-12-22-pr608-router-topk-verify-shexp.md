# 2026-12-22 — PR #608 router + topk-moe verify-width fold and RDNA4 shared-expert-down co-launch (r603)

Linux gfx1201 / ROCm 10.2 measurements for contributor PR #608 (`@briansp2020`, register), promoted in
`v20-6a72ead81-r603` (tree `122fd4469e6a57943923fd52ec9bd6ae6202158e`, derived tip `c593f7abb`).
The contributor's Windows/2x R9700 arms remain theirs (`archive/work/pr-608-router-topk-shexp-r602/`).

## Assessment

Sound and accurate; accepted with integration polish.  The three submitted commits apply cleanly on
r602, build warning-free, and are bit-identical with their switches on or off, as claimed.  The
shared-expert-down co-launch is default on after review (`GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN=0` kill switch)
per the default-on policy; its census line is log-gated.

## Router fold census and exactness

- Qwen3.6-35B-A3B UD-Q4_K_M (1 GPU, MTP-3): census `n_experts 256 T 4 f32: folded` and `T 4 bf16:
  folded` (layer 40's BF16 router), padded `T 1 f32` fold; default == `GGML_CUDA_ROUTER_TOPK=0` greedy
  text (`80343937fde1`).
- Flash-Next UD-IQ4_XS (2 x R9700 `-sm tensor --n-cpu-moe 24`, MTP-3): census `n_experts 512 T 4 f32:
  folded`; default, `SHEXP_DOWN=0` and `ROUTER_TOPK=0` all read `36730348e926` (128 chars at n=24);
  co-launch check mode (graphs off) `1000 calls, mismatched words: down 0, router 0` on both devices;
  a 64-token check run read the same text as the default arm.
- `gate-prefill-logits.sh --model Qwen3.6 UD-Q4_K_M --ctx 512 --chunks 4 --ub 4 --pin
  ROCBLAS_USE_HIPBLASLT=0 --ab "GGML_CUDA_ROUTER_TOPK=0"`: **0.000000 / 100.000 %** (base PPL 5.1495).
- Canonical `gate-prefill-logits.sh` (Qwen3.8-27B Q8_0): **0.000000 / 100.000 %**.
- Qwen4-35B-A3B Q4_K_M MTP-3 default == `ROUTER_TOPK=0` (`aad7894a9cdf`).
- NemoChonk UD-Q4_K_XL MTP-3 default == `SHEXP_DOWN=0` == `ROUTER_TOPK=0` (`7c30b7613866`; router has
  bias so the fold declines and co-launch stays inert).
- gfx1100 (`fingon`) Qwen3.6-35B-A3B IQ3_S MTP-3: default == `ROUTER_TOPK=0` ==
  `RDNA3_VERIFY=0` (`86b7f9b5aa80`, 73 chars); census T=4 F32 folds by default (20 folded lines) and
  0 under `ROUTER_TOPK=0` / `RDNA3_VERIFY=0` (T=1 line remains).
- Gate 76 `scripts/gate-router-topk.sh`: **PASS** (all census/switch/text/check arms, GPU journal clean).

## Performance

2 x R9700 gfx1201, Flash-Next UD-IQ4_XS + Q4_K_M MTP head, `-sm tensor -mg 0 -fa on -c 65536
-ctk q8_0 -ctv q8_0 --n-cpu-moe 24 -np 1`, `GGML_CUDA_SLAB_HEADROOM_MIB=4096`,
`MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`, `--spec-type draft-mtp --spec-draft-n-max 3`,
greedy seed 42, 3 x 256-token `/completion` requests per load (chats 2-3 steady state), two rounds
interleaved:

| arm | chats 2/3 (round 1) | chats 2/3 (round 2) | chats 2/3 (final) | steady mean |
|---|---:|---:|---:|---:|
| r601 stock | 87.22 / 88.17 | 86.03 / 88.01 | — | 87.36 |
| r603 fold + co-launch off | 87.19 / 88.91 | 86.49 / 88.46 | 87.12 / 89.13 | 87.90 |
| r603 shipped default (co-launch on) | — | — | 87.24 / 89.50 | 88.37 |

(The `fold + co-launch off` rows came from the pre-flip binary with `SHEXP_DOWN` left off / explicitly
set to 0; an explicit `SHEXP_DOWN=1` run of the same binary read 87.64/89.84 and 87.37/89.33 = 88.54,
which is the path the shipped default now takes — the final default-vs-off pair measured 88.37 vs
88.13 (**+0.3 %**) and 88.37 vs r601 87.36 (**+1.2 %**); the contributor measured +1.8..2.1 % on
their 2 x R9700 box.)  Text on every arm: `36730348e926`.

Plain decode `llama-bench tg128 -r 3` (2 rounds, `-t 12`, `ROCBLAS_USE_HIPBLASLT=0`): Qwen4-35B-A3B
Q4_K_M 2-GPU tensor 97.80/99.08 (r601) vs 98.68/99.13 (r603); Qwen3.6-35B-A3B Q4_K_M 1 GPU
114.16/117.30 (r601) vs 116.58/117.18 (r603) — neutral to +0.5 %.

## Release gates

- Whole-set `all` build rc 0 (0 warnings); `validate-set.sh` PASS; `check-shlib-symbols.sh` 16/16;
  `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS.
- `gate-grid-stall-pad.sh` **PASS** (MoE probe 120 `router_topk_moe` pads; pad == pad0 text).
- `gate-fusion-alias-copy.sh` PASS (fused vs chain 0.000041 / 100.000 %; topk fold on/off same class;
  trace `FIRE router=1 experts=256 n_rows=2`).
- `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`,
  3-device tensor).
- MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, draft-mtp n3, bf16 KV):
  `none == draft-mtp` all axes — R `87870767ff66`, P `10f14bdc5bbc`, C `46a0796cda57`, K
  `b99f18798b64`.
- `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG 36.93 /
  140.04 / 236.30 t/s).
- Coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor.
- Cross-arch carrier builds rc 0 on gfx1100 (`fingon`, 9B coherence `116 chars 0fcee4c7c9cb`) and
  gfx1151 (`halo`, 4B `7e6229b260f6`); gfx1100 Qwen3.6 IQ3_S MTP-3 text identical across default/
  `ROUTER_TOPK=0`/`RDNA3_VERIFY=0` (`73 chars 86b7f9b5aa80`).
