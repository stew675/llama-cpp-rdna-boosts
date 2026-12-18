# RDNA3 / RDNA3.5 MMB exact dense kernels (Option B) — resolved r557

**Status: RESOLVED at r557 (2026-12-18).**  The exact per-32 `Q8_1 x INT8-WMMA` dense path now serves
gfx1100 (RDNA3_0) and gfx1151 (RDNA3_5) for `Q5_0`, `Q8_0`, `IQ4_NL` and `IQ3_S` (standalone GEMM and fused
dense `gate+up+SwiGLU`), default ON.  The divergent pre-S10 generic BF16 dense tile stays opt-in behind
`GGML_CUDA_MMB_DENSE=1` (and `GGML_CUDA_MMB_DENSE_TYPES=<csv>`), preserving its recorded
**0.015982 / 96.848 %** cost while the default reads **-0.000005 / 100.000 %** vs same-tree
`GGML_CUDA_MMB=0` on both boxes.

## Starting point (r556, `v20-c4b6890f8-r556`)

A8 (`archive/work/rdna3-mmb-bf16-precision/`) had reverted the non-RDNA4 generic BF16 density path to
opt-in.  Exact default on gfx11, but slower than the old BF16 path: gfx1100 pp512/2048/4096
**-1.9 / -3.6 / -3.5 %**, gfx1151 **-23.1 / -7.4 / -8.0 %** vs `GGML_CUDA_MMB_DENSE=1`.  The target was
Option B: a gfx11 exact INT8-WMMA dense kernel using the first-gen 16-byte WMMA fragment, recovering and
beating the old speed without giving up exactness.

## Implementation (block `0006`)

All in `ggml/src/ggml-cuda/mmb.cu` (plus three larger exact-tile cases in `tests/test-backend-ops.cpp`):

1. **gfx11 WMMA fragment shim.**  Explicit `RDNA4` / `RDNA3` guards around the exact-kernel WMMA
   primitives: gfx12 keeps the 8-byte `v2i` fragment (`8*hi` half split, accumulator `m = 8*hi + e`);
   gfx11 uses the 16-byte `v4i` fragment carrying the full K row (duplicated across hi halves), loaded as
   two 8-byte words so `LD=72` stays 8-byte aligned; accumulator `m = 2*e + hi`, `n = l16`.  Confirmed
   against a standalone CPU-reference WMMA oracle on both gfx1100 and gfx1151 before any model run.
2. **Admission.**  The four exact-path supported predicates accept `RDNA4` or `RDNA3`; the four launch
   asserts and the dense-GLU launcher accept both.  On gfx11 the exact path is declined when the explicit
   generic-dense opt-in selects the type (`mmb_gfx11_generic_dense_optin`), so `MMB_DENSE=1` / `DENSE_TYPES`
   restore the old BF16 tile rather than being silently shadowed.  Existing per-type kill switches
   (`GGML_CUDA_MMB_{Q50,Q80,IQ4NL,IQ3S}_I8` / `_GLU` / `_MIN_T`) and censuses are reused.
3. **Routed MMB skipped-slot fix (found during validation).**  `ggml_cuda_mul_mat_id_mmb` and
   `ggml_cuda_mul_mat_id_mmb_glu` passed `dst = nullptr` to `ggml_cuda_launch_mm_ids_helper`; on gfx1151
   (the only validated arch whose default enables routed MMB) `MUL_MAT_ID skip=1` left `id=-1` rows
   unwritten (NaN).  Both launchers now pass the real destination and strides, matching the r491 MMQ pair
   contract.  This was pre-existing in r556, not caused by Option B.
4. **Tests.**  Added `1536x1536` `MUL_MAT` cases for `IQ4_NL`/`Q5_0`/`IQ3_S` so `test-backend-ops` reaches
   the 128x128 tile on gfx1100 (`nsm*2 = 96`) as well as the 64x64 tile at default `min_t=128`.

## Verification (r557 tree `104b15260eec61035db9a9e8a329195457e3ed7d`, derived tip `1ce209c0e`)

**Exactness** (27B Q5_0 GDN point, `prompts/kld-corpus-35b-in-domain.txt`, ctx 2048 x 8 chunks, ub 2048,
1 device, `ROCBLAS_USE_HIPBLASLT=0`, base arm `GGML_CUDA_MMB=0`, base-a8 PPL 2.5097, sha256 `1a152bba...`):

| box | r556 default | r557 default | r557 `MMB_DENSE=1` |
|---|---|---|---|
| gfx1100 `fingon` | -0.000005 / 100.000 % PASS | **-0.000005 / 100.000 % PASS** | 0.015982 / 96.848 % FAIL |
| gfx1151 `halo` | -0.000005 / 100.000 % PASS | **-0.000005 / 100.000 % PASS** | 0.015982 / 96.848 % FAIL |

Census on both boxes: `MMB_Q50_CENSUS ... gemms=496 dense_128=272 dense_64=96 glu_pairs=64 fallback=0(...)`.

**Performance** (`llama-bench -ngl 99 -fa 1 -p 512,2048,4096 -n 0 -b 2048 -ub 2048 -r 2 -t 8 --lazy-mode off`,
2 interleaved rounds, averages t/s):

| box | arm | pp512 | pp2048 | pp4096 |
|---|---|---:|---:|---:|
| gfx1100 | r556 default (`Q50_I8=0`) | 1233.8 | 1270.7 | 1256.9 |
| gfx1100 | old BF16 (`MMB_DENSE=1`) | 1238.5 | 1312.8 | 1300.6 |
| gfx1100 | **r557 default** | **1281.4** | **1354.6** | **1339.7** |
| gfx1151 | r556 default (`Q50_I8=0`) | 395.5 | 449.3 | 445.1 |
| gfx1151 | old BF16 (`MMB_DENSE=1`) | 500.7 | 487.3 | 484.3 |
| gfx1151 | **r557 default** | **543.7** | **525.0** | **517.2** |

- gfx1100: **+3.9 / +6.6 / +6.6 %** vs r556 default; **+3.5 / +3.2 / +3.0 %** vs old BF16.
- gfx1151: **+37.5 / +16.9 / +16.2 %** vs r556 default; **+8.6 / +7.7 / +6.8 %** vs old BF16.

**Oracles and text (both gfx11 boxes):** `test-backend-ops` `MUL_MAT` q5_0 **68/68**, q8_0 **133/133**,
iq4_nl **98/98**, iq3_s **61/61**; fusion q5_0/iq4nl/iq3s **1/1**, q8_0 **162/162**; `MUL_MAT_ID`
**1609/1609**; `skip=1` MUL_MAT_ID **460/460**, fusion **337/337**.  Same-seed greedy text
(`prose-rdna-boosts.txt`, seed 42, temp 0, n=24, `-c 4096`) default == `MMB=0` =
**96 chars sha=db556809f0e6**.

**RDNA4/delivery:** canonical `gate-prefill-logits.sh` **0.000017 / 99.922 %**, `gate-mmb-fp8.sh` PASS,
`gate-mmb-i8.sh` PASS (21/0/3), coherence `1c5d32ac537d`, `check-shlib-symbols.sh` 16/16,
`check-gen-docs.sh` OK, `check-gpu-faults.sh` clean, `validate-set.sh` PASS (strict 21/21, tree match,
closure 0, rung 0 unexplained / 2 new).

## Reproduce

```
# gfx11 (fingon/halo), build ~/llama-scratch/build-rocm (GPU_TARGETS=gfx1100|gfx1151)
HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 ~/gate529/scripts/gate-prefill-logits.sh \
  --base-dir ~/gate529/base-a8 --model ~/models/Qwen3.8-27B-Q5_0.gguf \
  --ppl ~/llama-scratch/build-rocm/bin/llama-perplexity \
  --corpus ~/gate529/prompts/kld-corpus-35b-in-domain.txt --ctx 2048 --chunks 8 --ub 2048
# opt-in arm: add --candidate-env "GGML_CUDA_MMB_DENSE=1"  (expects 0.015982 / 96.848 % FAIL)
# census: GGML_CUDA_MMB_LOG=1 with llama-perplexity --chunks 1 (MMB_Q50_CENSUS gemms=496)
# ops: build-rocm/bin/test-backend-ops -o MUL_MAT -p type_a=q5_0 (and q8_0/iq4_nl/iq3_s);
#      -o MUL_MAT_FUSION -p type=q5_0; -o MUL_MAT_ID
# perf: llama-bench -m ~/models/Qwen3.8-27B-Q5_0.gguf -ngl 99 -fa 1 -p 512,2048,4096 -n 0 \
#       -b 2048 -ub 2048 -r 2 -t 8 --lazy-mode off   (default / Q50_I8=0 / MMB_DENSE=1)
```

Raw logs are in `logs/` here (KLD gates, censuses, benchmark rounds, RDNA4 gates, validate-set).

## Record

`WORKLOG.md` 261218.010-.011; `INVARIANTS.md` r557; `DIAGNOSTIC.md` §10.2/§10.6-§10.9;
`ENVIRONMENT.md` §10.2/§10.5-§10.8; `patches/README.md` 261218.010;
`benchmarks/2026-12-18-rdna3-mmb-exact-dense.md`; `TODO.md` #474 note; predecessor
`archive/work/rdna3-mmb-bf16-precision/`.
