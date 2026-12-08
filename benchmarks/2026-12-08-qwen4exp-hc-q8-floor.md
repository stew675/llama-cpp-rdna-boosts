# Qwen4-35B-A3B: the qwen4exp `hc_*` keep-at-Q8_0 quantize floor (issue #433 follow-up)

**Date** 2026-12-08 (r455).  **Change** `llama_tensor_get_type_impl` floors a `LLM_ARCH_QWEN4EXP` `hc_` tensor at
Q8_0 (block `0012`).  **Why** the fused hyper-connection paths that r432 added (the quantize-once up+collapse path
and the combine-to-mix matcher) take **Q8_0 or float** hc weights only, so a stock K/IQ quant of Qwen4-35B-A3B left
all 80 trunk mixers on the unfused chain: more launches per token and a worse KL than the 0.3-0.6 % of params the
Q8_0 weights cost.  The rule changes what `llama-quantize` produces; it changes no runtime code.

## Setup

| item | value |
|---|---|
| source | `/llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` (lmstudio Q8_0) |
| stock file | `llama-quantize --allow-requantize … Q4_K_M`, r454 tree (no rule) |
| rule file | the same command on the r455 tree (block `0012` amended) |
| corpus (KLD) | `/llm/models/wikitext-2-raw/wiki.test.raw`, `-c 512 --chunks 10`, `-fa on` |
| KLD base | the Q8_0 source itself, `--save-all-logits`, 3× gfx1201 `-sm tensor`; base PPL 7.9788 |
| speed | `llama-bench -fa 1 -ngl 99 -p 0 -n 128 -r 5`, interleaved rounds, `ROCBLAS_USE_HIPBLASLT=0`, `-lzm off` |
| gate | `scripts/gate-hc-fusions.sh` (MODEL = the rule file, 3 devices `-sm tensor`, `NGEN=64`, `SOFT_EXPECT=""`) |

The two files differ **only** in the `hc_*` tensor types: same source, same quantizer, same `Q4_K_M` body.  That is
what makes the A/B a measurement of the rule and not of a different quantization.

The KLD self-check (the Q8_0 source against its own saved base) reads mean KLD **0.000000** and same-top-p
**100.000 %**, so the point's machinery is sound.

## The type decision (dry run, and the size cost)

`llama-quantize --dry-run Q8_0 Q4_K_M` on the stock tree reads `34396.35 MiB` with the 168 hc matrices at
**q4_K ×147 + q6_K ×21**; on the rule tree it reads `34554.63 MiB` with all 168 at **q8_0** (the 84 hc norms stay
f32 in both).  The reporter's own dry run is `34396 → 34555 MiB`, i.e. the reproduction is exact.

| type | stock MiB | rule MiB | delta |
|---|---:|---:|---:|
| Q2_K | 23821.61 | 24061.78 | +1.01 % |
| Q3_K_S | 25986.63 | 26200.88 | +0.82 % |
| Q3_K_M | 27576.67 | 27779.35 | +0.73 % |
| Q3_K_L | 28935.82 | 29128.60 | +0.67 % |
| Q4_0 | 30464.05 | 30633.33 | +0.56 % |
| Q4_K_S | 33076.53 | 33244.54 | +0.51 % |
| Q5_K_S | 38340.28 | 38467.24 | +0.33 % |
| Q5_K_M | 39108.29 | 39229.58 | +0.31 % |
| Q6_K | 48921.35 | 49003.34 | +0.17 % |
| IQ4_NL | 30717.32 | 30885.33 | +0.55 % |
| IQ4_XS | 29727.12 | 29905.40 | +0.60 % |
| MXFP4_MOE | 40475.51 | 40475.51 | unchanged (already Q8_0) |
| Q8_0 | 57203.51 | 57203.51 | unchanged |

The written Q4_K_M files are `36 078 191 712` bytes (stock) and `36 244 164 448` bytes (rule): **+159.2 MiB
(+0.46 %)**, matching the reporter's +0.46 %.

## Kernel selection

`GGML_CUDA_HC_UP_CENSUS=1` on the stock file prints **nothing** in the 1..8-token band; on the rule file it prints

```
hc up: up=lowrank256-rows8 nt=2 n_embd=2048 hc_lr=256 rpb_up=8 blocks_up=8 fuse=1
hc up: up=lowrank256-rows8 nt=1 …
hc up: up=lowrank256-rows8 nt=4 …
```

so the rule really moves the file onto the fused path, and the census is the only oracle for that decision (every up
kernel is bit-identical).

`scripts/gate-hc-fusions.sh` on the rule file **PASSes**: every HARD arm reads one text (333 chars,
`fbcf169a7d57`), `defaults == all_ops` (the tensor split's `dsv4_hc_post` auto state), the census arm reads
`lowrank256-rows8` and its `GGML_CUDA_HC_UP_PRELOAD=0` control reads `silu-dot-generic`, and the shared-expert fold
arm is green.  The numeric arms (`dsv4_pre/post`, `all_ops`) differ from the true chain as documented and have no
anchor for this new file/state, which is why the run passed `SOFT_EXPECT=""`.

## Quality (mean KLD against the Q8_0 base, 10 × 512 wikitext)

| file | mean KLD | same top p | PPL |
|---|---:|---:|---:|
| stock Q4_K_M | 0.389487 ± 0.012311 | 75.294 ± 0.854 % | 10.422890 |
| rule Q4_K_M | **0.090726 ± 0.003417** | **87.098 ± 0.664 %** | **8.069020** |

So the hc floor is a **77 % lower mean KLD** and **+11.8 points of same-top-p** at `+0.46 %` size.  The direction
and the mechanism agree with the reporter's per-file table; the absolute values differ because this point uses a
Q8_0 reference (not BF16), raw wikitext (not their mixed corpus), 512-token chunks (not 2048) and a 3-device
`-sm tensor` run (not one W7800).  The reporter's Q4_K_M point reads 0.1378 → 0.0832 with same-top-p 75.3 → 87.2 %
against a BF16 base; the same-top-p pair is essentially the same and the KLD ratio moves the same way.

## Speed

**2 × gfx1201 (R9700), `HIP_VISIBLE_DEVICES=0,2`, `-sm tensor`, `-lzm off`**, three interleaved rounds:

| round | stock tg128 | rule tg128 |
|---|---:|---:|
| 1 | 98.10 ± 1.60 | 111.24 ± 1.66 |
| 2 | 97.79 ± 1.46 | 110.96 ± 1.32 |
| 3 | 97.97 ± 1.59 | 111.68 ± 1.68 |
| **median** | **97.97** | **111.24** (**+13.5 %**) |

The same pair on **3 devices** (`0,1,2`) is recorded for completeness but is **not** the clean arm: the stock file
reads 85.77 / 90.00 / 86.95 and the rule 112.26 / 112.31 / 112.44.  A 3-device tensor split is unstable for this
model (the stock spread alone is 4.2 t/s), so the 2-device arm is the reference.  The rule still wins there
(+29 %), it just pays a larger fixed all-reduce cost per (fewer) launch.

**gfx1100 (fingon, 7900 XTX 24 GiB, `-ngl 99 -ncmoe 39 -lzm off`), the same two files**, three interleaved rounds:

| round | stock tg128 | rule tg128 |
|---|---:|---:|
| 1 | 112.45 ± 1.14 | 133.28 ± 6.80 |
| 2 | 113.54 ± 1.28 | 139.48 ± 1.73 |
| 3 | 113.74 ± 0.73 | 139.68 ± 0.97 |
| **median** | **113.54** | **139.48** (**+22.8 %**) |

The gfx1100 census repeats the same split: silent on the stock file, `lowrank256-rows8` on the rule file.

**gfx1151 (halo, Strix Halo).**  Halo has the same Q8_0 source, so the pair was cut there with the r455 build once
space allowed.  Same files, same `-lzm off` / `ROCBLAS_USE_HIPBLASLT=0`, three interleaved rounds, one device:
stock **61.09 / 61.09 / 61.13** (median 61.09), rule **65.91 / 65.87 / 65.91** (median **65.91**, **+7.9 %**).  The
census is silent on the stock file and reads `lowrank256-rows8` on the rule file.  As a cross-check, the mechanism
was also measured on the existing `Qwen4-35B-A3B-UD-IQ4_NL` file (trunk hc already Q8_0, 6 MTP-layer ones at Q5_K):
the two fused paths are worth **56.72 / 56.71 → 53.79 / 53.77 t/s** with `GGML_CUDA_HC_UP_PRELOAD=0
GGML_CUDA_FUSE_HC_COMBINE_MIX=0` as the control (**+5.4 %**), the same figure as r432 on that box.

## What this does not measure

* The other quant types' quality and speed (only the dry-run type/size decision is reproduced for them above).
  Their hc types and sizes are the reporter's, and the delivery's rule reproduces them exactly; a per-type
  re-validation of every produced file is the reporter's follow-up scope, not this release's.
* A BF16 hc arm: the reporter measured Q8_0 and BF16 hc as quality-equal (KLD 0.0829 vs 0.0828) with BF16 4.4 %
  slower on the fused path, which is why the floor is Q8_0 and a float target is left alone.
* The `ssm_beta_alpha` K-type fold the report mentions (a separate mechanism, block `0011`, not shipped here).

## How to use it

There is no switch to enable: the floor is in `llama-quantize` from r455 on, and the fused paths are default-on at
runtime.  Quantize from a Q8_0 or BF16/F16 source with the r455 (or later) build:

```
llama-quantize --allow-requantize <source.gguf> <out.gguf> Q4_K_M
```

`--allow-requantize` is only needed when the source is itself quantized (Q8_0 counts).  Do not pass `--pure`, and do
not name the hc tensors in `--tensor-type`: both bypass every floor.  A file produced before r455 keeps the types it
was written with; re-quantize it from its source.  A Q8_0 file already meets the floor (all 168 hc matrices are
Q8_0), and an unsloth UD file keeps the trunk at Q8_0 too, so neither needs anything doing.

Check a produced file with the census.  A stock file prints nothing; a floored one prints `up=lowrank256-rows8` for
`nt` 1..8:

```
GGML_CUDA_HC_UP_CENSUS=1 llama-cli -m <out.gguf> -ngl 99 -n 8 -lv 4 ...
```

The runtime switches are only for A/B: `GGML_CUDA_HC_UP_PRELOAD=0` takes the reference-block emulation,
`GGML_CUDA_FUSE_HC_COMBINE_MIX=0` the chain matcher, and `LLAMA_FUSED_HC_MIX=0` the whole unfused mixer chain.
