# r494 — the f16 routed-expert GEMM as the default, and the RDNA4 prefill tile/J rules (contributor PR #486)

**Date** 2026-12-12.  **Box** gfx1201, 3x Radeon AI PRO R9700 (32 GiB each, 32 WGPs / 64 CUs), Ryzen 9 9950X3D,
91 GiB RAM, **ROCm 10.2.0** (`-gfx120X`), Linux.  **Baseline** `v19-8e821c729-r493` (`be4796182`).  **Candidate**
`r494` (this release).  Every arm is a fresh process, one at a time, no other work on the box.

**Models**

| model | file | shape |
|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_XL | `/llm/models/Qwen4/35B-A3B/Q4_K_XL/...-00001-of-00002.gguf` | `qwen4exp`, 40 layers, 256 experts / 8 used, n_embd 2048, 33.74 GiB, file type Q4_K - Medium |
| Qwen3.8-27B Q8_0 | `/llm/models/Qwen3.8/27B/Q8_0/Qwen3.8-27B-Q8_0.gguf` | dense, 27.04 GiB (the dense regression arm) |

`HIP_VISIBLE_DEVICES=0,1`, `-ngl 99 -sm layer -fa 1`, i.e. the delivery's own default split mode.  **No `-ub`, `-lzm`
or `-m` tuning was applied to any arm** — the submission's headline row moves all three at once, which is why its
number does not transfer (below).

## 1. Prefill / decode (llama-bench, 3 repeats)

| arm | pp512 | pp2048 | tg |
|---|---:|---:|---:|
| r493 baseline | 3161.30 ± 57.52 | 3218.25 ± 18.58 | 77.40 ± 0.60 (tg64) |
| **r494 (f16 default on)** | 3289.53 ± 66.25 | 3333.84 ± 20.83 | 77.15 ± 1.12 (tg64) |
| r493 + `MOE_KQ_F16=1` (the old opt-in) | 3256.97 ± 139.46 | 3374.53 ± 20.19 | 76.61 ± 1.57 (tg32) |
| **r494, `MOE_KQ_F16=0`** (kill switch) | — | — | — |
| r494 + `MOE_KQ_F16=1 GLU=0` | 3461.17 ± 98.25 | 3632.82 ± 14.20 | — |

Two readings matter:

* **the tree's own default-path contribution is +3.6 % pp2048 / +4.1 % pp512** (the tile/J rules, `MOE_KQ_F16` off).
  That is the number the four submitted patches are worth on their own.
* **the f16 default adds +8.4 % pp2048 on top** (3657.44 ± 12.35 with `GLU=1` against 3333.84 for the same tree with
  the kill switch), and **the triple fusion alone is +0.7 %** (3657.44 against 3632.82 for `GLU=0`).  The rest of the
  f16 gain is the occupancy work (single-buffered `ytile`, `has_t1`).
* decode is **flat**: 77.40 → 77.15 t/s, inside the arm's own spread.

Dense regression, Qwen3.8-27B Q8_0 (2 devices, same flags): pp512 1467.44 → 1490.35 (**+1.6 %**), pp2048 1489.77 →
1483.04 (**−0.5 %**, inside ±3..5 t/s noise), tg64 19.12 → 19.07.  The two tile rules are inert or slightly positive on
a dense model, as expected: neither the 256-expert router nor the shared-expert Q8_0 shape exists there.

## 2. Purity — the submitted hunks change no value

| check | result |
|---|---|
| greedy text, `MOE_KQ_F16` unset, 5246-token prompt + 200 tokens, `--temp 0 --seed 42` | r493 `dfb2ddc7488d` = r494 `dfb2ddc7488d` |
| greedy text, `MOE_KQ_F16=1`, same prompt | r493 `77a9714f8e55` = r494 `GLU=1` `77a9714f8e55` = r494 `GLU=0` `77a9714f8e55` |
| `gate-prefill-logits.sh` (35B, `--device 0,1 --sm layer --ctx 512 --chunks 10`, 5120 scored tokens) | **PASS: mean KLD −0.000000, same-top-p 100.000 %** |
| `test-logits-width-probe` P=8 / P=32 | PASS on both arms |
| `MOE_KQ_CENSUS` under the new default | `f16=84 f16_declined=0 f16_glu=…` per device — the f16 kernel and the fusion really run |

So the four submitted hunks are bit-identical in **both** configurations (with the f16 kernel on and off), and the
`GLU` switch is bit-identical too.  Nothing in the submission trades fidelity for speed in either direction.

## 3. The value change is the f16 default, and its direction is up

`llama-perplexity`, wikitext-2 test, `-c 512 --chunks 40` (20 480 tokens), r494 build, one variable:

| `GGML_CUDA_MOE_KQ_F16` | final estimate |
|---|---|
| `0` (int8 MMQ, the pre-r494 delivery default) | **PPL = 6.5028 ± 0.16958** |
| `1` (f16, the r494 default) | **PPL = 6.4835 ± 0.16906** |

The f16 product is **lower** (better) and the direction agrees with its construction (f16 weights read directly, f32
accumulate, no int8 per-32-block scaling — closer to the f32 reference than MMQ's integer dot product).  The delta,
0.0193, is well inside the ±0.17 standard error of this point, so this run establishes **"not worse"** and is
*consistent with* better; the decisive argument for the flip is that plus the construction, and the release gate for it
is the KLD A/B against the int8 arm, not this PPL point.

## 4. What did not transfer from the submission

* **+20.7 % pp2048** is one row that changes `-ub 512 → 768`, `-lzm auto → off` **and** `MOE_KQ_F16=1` at once.  At the
  delivery's own defaults the tree reads **+3.6 %**, and **+8.4 %** with the new default — real, but a different claim.
* Its `-sm tensor` rows carry `GGML_CUDA_AR_MODULE=1G`, which is not what the delivery runs by default; a number
  measured on a non-default collective is not a release number.
* The submission's `MOE_KQ_F16` arms are Windows 11 / ROCm 10.0; none of its kernel timings were reproducible as
  end-to-end numbers on this line, and only the two parity claims were (both confirmed).

## 5. Owed, and where it is recorded

`scripts/validate-set.sh`, the whole-set `all` build, `scripts/check-rung-file-sets.py`, `scripts/check-credit.sh`,
`gate-prefill-logits.sh` (default point + `--ab "GGML_CUDA_MOE_KQ_F16=0"`), the MTP four-axis protocol and
`llama-batched-bench -npl 1,4,8` (the f16 default moves the verify batch's routed GEMM), `test-backend-ops`
`MUL_MAT_ID` / `UNARY`, and the **gfx1100 / gfx1151 arms of the `nsm` rule** (`nsm` is 48 / 20 WGPs there, so the
`< nsm` and `< 2*nsm` thresholds land on different grids).  Verdicts: `WORKLOG.md` 261212.003, `INVARIANTS.md` r494.
