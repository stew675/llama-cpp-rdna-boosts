# r557 — exact gfx11 MMB dense kernels (Option B) and routed skip-slot zeroing

Date: 2026-12-18 (r557, tree `104b15260eec61035db9a9e8a329195457e3ed7d`, derived tip `1ce209c0e`).
Block: `0006` (`ggml/src/ggml-cuda/mmb.cu`, `tests/test-backend-ops.cpp`).
Predecessor: r556 (`v20-c4b6890f8-r556`) reverted the non-RDNA4 generic BF16 dense tile to opt-in
(`GGML_CUDA_MMB_DENSE=1`) after A8 measured **0.015982 / 96.848 %** on gfx1100 and gfx1151.

## What changed

- The exact per-32 `Q8_1 x INT8-WMMA` dense path (`Q5_0`, `Q8_0`, `IQ4_NL`, `IQ3_S`, both the standalone
  GEMM and the fused dense `gate+up+SwiGLU`) now also serves **RDNA3/RDNA3.5 (gfx11)**.  The gfx11 WMMA
  fragment layout was added beside the gfx12 one behind explicit `RDNA4` / `RDNA3` guards:
  - gfx12 (existing): 8-byte `v2i` fragment, halves split the 16-byte K row (`8*hi`), accumulator
    `m = 8*hi + e`.
  - gfx11 (new): 16-byte `v4i` fragment carrying the whole K row, duplicated across wave halves, loaded
    as two 8-byte words (keeps `LD=72` 8-byte aligned); accumulator `m = 2*e + hi`, `n = l16`.
  The standalone gfx11 fragment oracle confirmed the map against a CPU reference on both gfx1100 and
  gfx1151 before trusting model text.
- Types without an exact kernel (including `Q6_K` `output.weight` on the measured model) stay on stock
  MMQ.  No approximate path was made default.
- `GGML_CUDA_MMB_DENSE=1` (or `GGML_CUDA_MMB_DENSE_TYPES=<csv>` selecting the type) keeps its documented
  meaning on gfx11: the exact path yields for that type and the pre-S10 generic BF16 dense tile is restored.
  Default/unset, `DENSE=0` and `MMB=0` stay exact.
- Routed MMB skip-slot fix (found while running `test-backend-ops -o MUL_MAT_ID` on gfx1151):
  `ggml_cuda_mul_mat_id_mmb` and its fused GLU launcher now pass the real destination to
  `ggml_cuda_launch_mm_ids_helper`, so skipped slots (`id = -1`) are zeroed instead of left unwritten.
  This was a pre-existing r556 failure, not caused by the exact dense work.

## Exactness

Point: `Qwen3.8-27B-Q5_0.gguf` (505 `Q5_0` + `Q6_K` `output.weight`), corpus
`prompts/kld-corpus-35b-in-domain.txt`, `-c 2048 --chunks 8 -ub 2048`, 1 device,
`HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0`, base arm `GGML_CUDA_MMB=0` (`base-a8`, PPL 2.5097,
sha256 `1a152bba...`).

| box | r556 default | r557 default | r557 `GGML_CUDA_MMB_DENSE=1` |
|---|---|---|---|
| gfx1100 (`fingon`) | -0.000005 / 100.000 % PASS | **-0.000005 / 100.000 % PASS** | 0.015982 / 96.848 % FAIL |
| gfx1151 (`halo`) | -0.000005 / 100.000 % PASS | **-0.000005 / 100.000 % PASS** | 0.015982 / 96.848 % FAIL |

The `-0.000005` is the existing F32 MMB residual; the new `Q5_0` exact kernel equals the stock MMQ
arithmetic at the gate's precision.  The `MMB_Q50_CENSUS` on both boxes is identical and non-vacuous:

```
MMB_Q50_CENSUS dev=0 mmb=1 glu=1 min_t=128 exact_per32=1 gemms=496 dense_128=272 dense_64=96
  glu_pairs=64 fallback=0(...,short_t=493)
```

## Performance

`llama-bench -ngl 99 -fa 1 -p 512,2048,4096 -n 0 -b 2048 -ub 2048 -r 2 -t 8 --lazy-mode off`,
`HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0`, 2 interleaved rounds; averages in t/s:

| box / arm | pp512 | pp2048 | pp4096 |
|---|---:|---:|---:|
| gfx1100 r556 default (`Q50_I8=0`) | 1233.8 | 1270.7 | 1256.9 |
| gfx1100 old BF16 tile (`MMB_DENSE=1`) | 1238.5 | 1312.8 | 1300.6 |
| gfx1100 **r557 default** | **1281.4** | **1354.6** | **1339.7** |
| gfx1151 r556 default (`Q50_I8=0`) | 395.5 | 449.3 | 445.1 |
| gfx1151 old BF16 tile (`MMB_DENSE=1`) | 500.7 | 487.3 | 484.3 |
| gfx1151 **r557 default** | **543.7** | **525.0** | **517.2** |

- gfx1100 r557 vs r556 default: **+3.9 / +6.6 / +6.6 %**; vs old BF16 opt-in: **+3.5 / +3.2 / +3.0 %**.
- gfx1151 r557 vs r556 default: **+37.5 / +16.9 / +16.2 %**; vs old BF16 opt-in: **+8.6 / +7.7 / +6.8 %**.

## Op oracles and text

- `test-backend-ops` on both gfx11 boxes: `MUL_MAT` `q5_0` **68/68**, `q8_0` **133/133**, `iq4_nl` **98/98**,
  `iq3_s` **61/61**; `MUL_MAT_FUSION` `q5_0`/`iq4_nl`/`iq3_s` **1/1**, `q8_0` **162/162**; `MUL_MAT_ID`
  **1609/1609**.
- The `1536x1536` case added to the IQ4_NL/Q5_0/IQ3_S cases reaches the 128x128 tile on gfx1100
  (`nsm*2 = 96`) at the default `min_t=128`; census on gfx1100 reads `dense_128=1 dense_64=4`, on gfx1151
  `dense_128=2 dense_64=3`.
- Routed skip fix on gfx1151: `MUL_MAT_ID` **1609/1609**, `MUL_MAT_ID -p skip=1` **460/460**,
  `MUL_MAT_FUSION -p skip=1` **337/337** (pre-fix 1605/1609 / 456/460, same on r556 default).
- Same-seed greedy text (`prose-rdna-boosts.txt`, seed 42, `--temp 0`, n=24, `-c 4096`, no `-lv`):
  default == `GGML_CUDA_MMB=0` = **96 chars sha=db556809f0e6** on both gfx11 boxes.

## RDNA4 and delivery checks

- Canonical `gate-prefill-logits.sh` (gfx1201, 27B Q8_0): **0.000017 / 99.922 %** PASS.
- `gate-mmb-fp8.sh` PASS, `gate-mmb-i8.sh` PASS (21 passed, 0 failed, 3 skipped).
- Coherence Qwen3.5-4B Q8_0 seed 42 n20 `-c 2048`: **100 chars sha=1c5d32ac537d**.
- `check-shlib-symbols.sh` 16/16, `check-gen-docs.sh` OK, `check-gpu-faults.sh` clean.
- `validate-set.sh` PASS (strict 21/21 fresh tarball, tree match, closure 0, rung 0 unexplained / 2 new
  defines, credit clean).

Raw logs: `archive/work/rdna3-mmb-exact-dense/logs/`.
Record: `WORKLOG.md` 261218.010-.011; `INVARIANTS.md` r557; `DIAGNOSTIC.md` §10.2/§10.6-§10.9;
`ENVIRONMENT.md` §10.2/§10.5-§10.8; `patches/README.md` 261218.010.
