# r555 — correctness audit A4: `GGML_CUDA_MOE_KQ_F16` reverts to opt-in

**Date** 2026-12-18.  **Box** gfx1201, 3x Radeon AI PRO R9700, Ryzen 9 9950X3D, 91 GiB RAM, **ROCm 10.2.0**
(`-gfx120X`).  **Tree** `8f841f7c33003553aeceaca86946d3563ee18fda` (derived tip `19156368d`), blocks `0006` + `0012`
amended, blocks `0000`-`0005`, `0007`-`0011`, `0013`-`0019`, `0300` replayed strictly.
**Model of record (reaching point)** `/llm/models/Qwen4/35B-A3B/Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`
(`qwen4exp`, 40 layers, mixed Q4_K/Q5_K/Q6_K routed experts), and the all-Q6_K
`/llm/models/Qwen3.6/35B-A3B/Q6_K/Qwen3.6-35B-A3B-UD-Q6_K-requant.gguf`.

## 1. Confident-point exact-fallback A/B (the A4 gap)

Point: `prompts/kld-corpus-35b-in-domain.txt` (sha256 `0818e79e012ed7e4…`), `-c 2048 --chunks 8 -ub 2048`,
`--device 0,1 -sm layer`, `ROCBLAS_USE_HIPBLASLT=0` pinned both arms.  Base arm
`GGML_CUDA_MOE_KQ_F16=0` (the exact chain: bit-identical int8 kernel for Q4_K/Q5_K, routed MMQ for Q6_K).

| model / point | arm | mean KLD ± | same-top-p ± | PPL | verdict (0.005 / 98.0 %) |
|---|---|---:|---:|---:|---|
| Qwen4-35B-A3B UD-Q4_K_XL | `MOE_KQ_F16=0` base | — | — | 2.007976 ± 0.033078 | reference |
| (base PPL 2.0085, base sha `4132a68e…`) | f16 opt-in (`=1`) | **0.007674 ± 0.000229** | **97.434 ± 0.175 %** | 2.008941 ± 0.033172 | **FAIL** |
| same point, same-kernel ubatch control | `=0` at `-c 2048` vs `=0` base at `-ub 256` | 0.007690 | 97.067 % | — | control (the point's own reordering) |
| Qwen3.6-35B-A3B UD-Q6_K | `MOE_KQ_F16=0` base | — | — | 1.4920 | reference |
| (all-Q6_K routed experts, base PPL 1.4920, base sha `ce045ee4…`) | f16 opt-in (`=1`) | **0.020436** | **97.886 %** | — | **FAIL** |

At the r494 flip point the record was 0.024373 / 94.941 % at base PPL 8.04 (unconfident).  The confident point is
still over both absolute limits, and the all-Q6_K point fails independently — a path over the limits is not a
default.  The same-kernel control at Qwen4 reads ~the same as the candidate (0.007690 / 97.067 %), so the point is
not capable of separating the switch from a ubatch reorder; that is why the absolute limits, not
`--allow-control-pass`, decide whether it is a default.

**Per-type sweep (temporary mask, removed after measurement; base = `MOE_KQ_F16=0` on the Qwen4 point):**

| f16 types enabled | Qwen4 UD-Q4_K_XL mean KLD / same-top-p |
|---|---|
| Q4_K only | 0.007947 / 97.226 % |
| Q5_K only | 0.007760 / 97.397 % |
| Q6_K only (down-only in this file) | 0.002803 / 98.448 % (PASS on this file only) |
| all three | 0.007674 / 97.434 % |
| all-Q6_K Qwen3.6 point (Q6_K only == all) | 0.020436 / 97.886 % |

No k-quant type is safe by itself across reaching models.

## 2. Direction evidence: BF16 reference (Qwen4-35B-A3B BF16)

BF16 baseline built with `/llm/models/Qwen4/35B-A3B/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf` on 3 devices
`-ngl 99 -sm layer -ncmoe 8 -fa on`, same corpus/ctx/chunks/ub (2048/8/2048), `ROCBLAS_USE_HIPBLASLT=0`:
BF16 PPL **2.0061 ± 0.03327** (8 chunks).

| arm (Q4_K_XL) | PPL | KLD vs BF16 ± | same-top-p vs BF16 |
|---|---:|---:|---:|
| `MOE_KQ_F16=0` (int8 exact chain) | 2.008474 ± 0.033147 | 0.016493 ± 0.000490 | 96.029 ± 0.216 % |
| `MOE_KQ_F16=1` (f16 opt-in) | 2.008941 ± 0.033172 | **0.015559 ± 0.000425** | 96.053 ± 0.215 % |

The f16 product is **0.00093 KLD closer** to the BF16 reference (and marginally higher same-top-p), confirming the
r494 construction argument.  That direction is retained on the opt-in arm; it does not override the delivery's
exact-fallback gate, which asks whether the default reproduces the exact chain within 0.005 / 98.0 %.  The BF16
reference base is `~/.cache/rdna-boosts/gates/bf16-ref-qwen4-35b-in-domain-ch8-ub2048.kld`.

## 3. Default restored and the exact IQ path decoupled

* Qwen4 UD-Q4_K_XL, default (f16 off) vs the `MOE_KQ_F16=0` base: **0.000000 / 100.000 % PASS**.
* Qwen3.6 UD-Q6_K, default vs its `=0` base: **0.000000 / 100.000 % PASS**.
* Qwen3.8-Flash-Next GSQ-RCO-IQ3_S (3 devices `-sm layer`, ctx 2048 / 2 chunks, `ROCBLAS_USE_HIPBLASLT=0`, base
  `GGML_CUDA_MOE_KQ_I8_IQ=0`, same-tree base PPL 1.4137): default **0.000000 / 100.000 %** and
  `GGML_CUDA_MOE_KQ_F16=0` also **0.000000 / 100.000 %** (decoupled), census `f16=68/64/60 f16_glu=34/32/30`.
  `GGML_CUDA_MOE_KQ_F16_IQ=1` still runs the r505 f16 IQ arm (`f16=30/26/40 f16_glu=15/13/20` on a 1-chunk arm).
* `MOE_KQ_CENSUS=1` on Qwen4 UD-Q4_K_XL (1 chunk, 2 devices): default `int8=58/36 f16=0 f16_declined=42/38
  f16_glu=0`; `GGML_CUDA_MOE_KQ_F16=1` `f16=42/38 f16_glu=21/19`; `=1 GLU=0` `f16=42/38 f16_glu=0`.

## 4. Performance (the cost of restoring the default; opt-in arm keeps the win)

`llama-bench -p 512,2048 -n 64 -r 5 -t 8 --lazy-mode off`, 2 devices `-sm layer -fa 1 -ngl 99`,
`ROCBLAS_USE_HIPBLASLT=0`, Qwen4-35B-A3B UD-Q4_K_XL:

| arm | pp512 t/s | pp2048 t/s | tg64 t/s |
|---|---:|---:|---:|
| default (`GGML_CUDA_MOE_KQ_F16` unset = off) | 4231.56 ± 69.34 | 4303.65 ± 17.42 | 78.17 ± 0.82 |
| `GGML_CUDA_MOE_KQ_F16=1` (opt-in) | 4602.71 ± 51.05 (**+8.8 %**) | 4675.00 ± 27.41 (**+8.6 %**) | 78.07 ± 0.54 (flat) |

`llama-batched-bench -npp 512 -ntg 128 -npl 1,4,8 -ctk q8_0 -ctv q8_0 -fa on -ngl 99 -sm layer -lzm off`
(Qwen4 UD-Q4_K_XL, 2 devices):

| arm | B=1 PP / TG | B=4 PP / TG | B=8 PP / TG |
|---|---|---|---|
| default | 3136.51 / 72.26 | 5259.68 / 212.08 | 6678.87 / 299.81 |
| `MOE_KQ_F16=1` | 4114.33 / 72.17 | 5566.85 / 210.99 | 7118.53 / 299.76 |

Decode is flat at every batch; the prefill gain is the opt-in arm's.

## 5. Oracles and coherence

* `test-backend-ops -o MUL_MAT_ID`: **1609/1609** default and **1609/1609** with `GGML_CUDA_MOE_KQ_F16=1` (census
  default `f16=41` = the exact IQ path only, opt-in `f16=84`).
* `test-logits-width-probe` `RS=0`, Qwen4 UD-Q4_K_XL, `prompts/prose-rdna-boosts.txt`, P=1024 ub=512:
  **width_purity=PASS** (flat and boundary worst maxdiff 0) default and with `GGML_CUDA_MOE_KQ_F16=1`.
* Coherence: Qwen3.5-4B Q8_0 seed 42 1 GPU n20 `1c5d32ac537d`, n24 `7e6229b260f6` == r554; Qwen4 UD-Q4_K_XL greedy
  `--temp 0 --seed 42 -n 40` `9c0a06e5e82d` with default == `MOE_KQ_F16=0` (and the same text on this prompt at `=1`).
* MTP: Qwen4 UD-Q4_K_XL `--spec-type none` == `draft-mtp` `474178b72629` (631 chars), acceptance **0.56552**
  (82 accepted / 145 generated, mean len 3.22, per-position `(0.865, 0.649, 0.405, 0.297)`).
* Canonical `gate-prefill-logits.sh` (27B Q8_0 wikitext, 40 x 512): **0.000017 / 99.922 %** (unchanged).
* `validate-set.sh` PASS (strict 21/21 fresh tarball, tree match, closure 0, syntax 66 == ratchet, credit clean,
  rung 0 unexplained / 0 new); whole-set `all` build rc 0; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16;
  GPU journal clean.

## 6. Record contradiction resolved

`benchmarks/r494-moe-kq-f16-and-prefill-tiles.md`'s hunk-purity table (**0.000000 / 100.000 %**) compares builds
with the f16 kernel in the **same** switch state (the four submitted hunks change no value in either configuration);
the flip A/B (**0.024373 / 94.941 %** at base PPL 8.04, now **0.007674 / 97.434 %** at the confident point) is the
value change of the switch itself.  Both are the same kernel measured with the switch pinned; neither contradicts
the other.  The default is now the exact chain (`GGML_CUDA_MOE_KQ_F16=1` opts in).

## Reproduce

```bash
# confident point: base = exact arm, candidate = f16 opt-in
BASE=/home/stew675/.cache/rdna-boosts/gates/prefill-logit-gfx1201-Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002-pROCBLAS-USE-HIPBLASLT-0-dev0-1-smlayer-ub2048-ch8-rocm-10.2.0-gfx120X.kld
./scripts/gate-prefill-logits.sh --base "$BASE" \
  --model /llm/models/Qwen4/35B-A3B/Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --corpus prompts/kld-corpus-35b-in-domain.txt --ctx 2048 --chunks 8 --ub 2048 \
  --device 0,1 --sm layer --pin "ROCBLAS_USE_HIPBLASLT=0" \
  --candidate-env "GGML_CUDA_MOE_KQ_F16=1"     # FAIL 0.007674 / 97.434 % -- the opt-in's recorded cost
# default vs base (should PASS 0.000000 / 100.000 %): same command without --candidate-env
# all-Q6_K point
./scripts/gate-prefill-logits.sh --base <Qwen3.6-UD-Q6_K base> \
  --model /llm/models/Qwen3.6/35B-A3B/Q6_K/Qwen3.6-35B-A3B-UD-Q6_K-requant.gguf \
  --corpus prompts/kld-corpus-35b-in-domain.txt --ctx 2048 --chunks 8 --ub 2048 \
  --device 0,1 --sm layer --pin "ROCBLAS_USE_HIPBLASLT=0" --candidate-env "GGML_CUDA_MOE_KQ_F16=1"
# BF16 reference
HIP_VISIBLE_DEVICES=0,1,2 ROCBLAS_USE_HIPBLASLT=0 ./build-rocm/bin/llama-perplexity \
  -m /llm/models/Qwen4/35B-A3B/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf \
  -f prompts/kld-corpus-35b-in-domain.txt -c 2048 --chunks 8 -ngl 99 -fa on -ub 2048 -b 2048 -t 8 -sm layer -ncmoe 8 \
  --kl-divergence-base <bf16-base.kld>
# performance (always --lazy-mode off)
HIP_VISIBLE_DEVICES=0,1 ROCBLAS_USE_HIPBLASLT=0 ./build-rocm/bin/llama-bench \
  -m <Qwen4-UD-Q4_K_XL> -ngl 99 -sm layer -fa 1 -p 512,2048 -n 64 -r 5 -t 8 --lazy-mode off
```

Record: `INVARIANTS.md` r555; `DIAGNOSTIC.md` §53; `ENVIRONMENT.md` §53; `patches/README.md` 261218.006;
`WORKLOG.md` 261218.006; `archive/work/correctness-audit-2026-12-15/RESOLUTION-A4.md`.
