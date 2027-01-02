# PR #722 resolution -- faster dense Q8_0 prefill GEMM on RDNA4 (two LDS buffers, integer-bias de-biasing, grouped rows) (r740, 2027-01-02)

**Submission.** Contributor PR #722 (`@briansp2020` / `bsp2020 <bsp2020@gmail.com>`, branch
`wip/q80-gemm-r735`), one commit adding the WIP campaign directory (README, logs, one
`ggml/src/ggml-cuda/mmb.cu` patch cut against r735).  Merged into `main` (`94298aae`) for
merged-PR acknowledgement; the whole directory moved here (no `wip/` stub).

**Outcome: accepted and integrated as an exact RDNA4 prefill-kernel optimisation on the r739 tree.**
All claims checked out against the code and reproduced here; no arithmetic or default-path change.
The one file (`ggml/src/ggml-cuda/mmb.cu`) was folded into block `0016` (last-touch owner of the
file; the kernel itself is block `0006`'s MMB layer) by `scripts/fold-into-blocks.py --fix-whitespace`.
No block added/renumbered/retired, `0300` unchanged, no new switch/env variable/CLI option/`#define`/
hub-header edit/`TODO`/numeric-register row, block messages unchanged.

## What shipped

RDNA4 branch (`#if defined(RDNA4)`) of `mmb_q80_exact_gemm_kernel`, with the old loop kept as the
`#elif defined(RDNA3)` branch:

- Two LDS buffers indexed by 64-K step parity and one LDS-only
  `__barrier(__CLK_LOCAL_MEM_FENCE)` per step instead of two `__syncthreads()`; the next step's global
  loads overlap the multiply.
- Exact int32-to-float without `v_cvt_f32_i32`: each WMMA chain starts at the integer bias `0x3E22F983`
  (the float bit pattern of `1/(2*pi)`); a per-32 int8 dot product `c` is bounded by `2^19`, so the
  bit-cast float is `bias + c * 2^-26` and the subtraction gives exactly `c * 2^-26`; weight scales are
  staged as `d * 2^26`, so `(c * 2^-26) * (d * 2^26)` rounds exactly like `float(c) * d` and the fmaf
  into the accumulator is unchanged.
- Grouped LDS row order (a lane's 2 weight rows / 4 token rows adjacent, `GA=136 B` / `GB=264 B`,
  `r_lds_b` gathers the four activation scales into one 16-byte load), a wave-uniform scalar loader role
  via `v_readfirstlane_b32`, and 16-byte write-back for tiles fully inside M (`m0 + BM <= M`); boundary
  tiles keep the per-element guarded path.
- Out-of-range M/T rows clamp the loader to the tile's last valid row instead of masking every fetch;
  their products are never written back.

## Claim verification

**Contributor arms (r735, 2x R9700 gfx1201, ROCm 10.2), recorded as theirs:** NemoChonk Nano UD-Q4_K_XL
`-sm tensor`, q8_0 KV, `-ub 2048 -b 4096`, MTP draft: 89K prompt 5,302-5,332 -> 5,534-5,535 t/s and 226K
5,107-5,111 -> 5,317 t/s (+4.1 %; short 3.8K about +4 %, r735 varied 4 % there); identical greedy text at
all three lengths; full-logit KLD 0.000000 / 100.000 % same top p against r735 (their max KLD 0.000061 is
r735's own self floor); 210 projection hashes; `test-backend-ops -o MUL_MAT` 4223/4223 both arms; gfx1100
disassembly of `mmb.cu` identical; decode/VRAM unchanged; no GPU faults.  Not covered by the contributor:
other dense Q8_0 models and one-GPU whole-model runs.

**Independent verification here (Linux ROCm 10.2, gfx1201 `radix` + 3x R9700 `soar`, gfx1100 `fingon`,
gfx1151 `halo`):**

- **Byte-identical prefill logits**, verified by sha256 of the `gate-prefill-logits.sh --record` base
  files against the unmodified r738/r739 default path:
  - Qwen3.5-4B Q8_0, ctx 512 / chunks 10 / ub 2048 (`MMB_Q80_CENSUS gemms=196 dense=134 glu_pairs=31`):
    `f233538083252d138d0a7131cb546b04936ee9c2fd7b494c91141ba2606e4725` in both arms;
  - Qwen3.8-27B Q8_0, ctx 512 / chunks 2 / ub 2048 (1 GPU and 3-device `-sm tensor`):
    `0b070f3d691be6c946535b719368c6bdb466effa35a983f4fae2c085bd31ce22` (1 GPU) and
    `e844f71e0c516812b995e9b14b27921c70d37fe7480c258af6a0d1ba00fe3b40` (3 GPU) identical.
  - Candidate KLD against those bases reads `-0.000000` / 100.000 % (4B, 1 GPU) and `-0.000000` / 100.000 %
    (27B, 3-GPU tensor); canonical `gate-prefill-logits.sh` (existing 2026-12-15 ROCm 10.2 base) reads
    `0.000017 / 99.922 %`, the same value r737/r738/r739 recorded against that base.
- **Same-seed greedy text:** short coherence 4B `111 chars sha=7e6229b260f6` (1 GPU layer and 3-GPU tensor);
  long `prompts/recall.txt` run (prefill reaches the kernel) `524 chars sha=aa910bf1d502` baseline vs
  patched; MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`,
  `draft-mtp n3` vs `none`, pinned) `none == draft-mtp` on all four axes: R `8910 2410a21f3f75`,
  P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`.
- **Op matrix:** `test-backend-ops -b ROCm0 -o MUL_MAT -p 'type_a=q8_0'` **189/189** on gfx1201 and
  **189/189** on gfx1100; on gfx1201 the six reachable kernel shapes (M>=128, T>=128, K%64==0) cover
  `M=193,T=257,K=320` (odd 5-block K, non-multiple M/T), `M=128,T=128,K=64` (single K step),
  `M=300,T=500,K=512`, `M=3968,T=512,K=1024`, `M=2688,T=384,K=1024`, `M=1025,T=383,K=1024`.  The full
  `MUL_MAT` matrix reads **4222/4223** on the unmodified r738 baseline and on the patched r740 build; the
  one failing case is `MUL_MAT(type_a=f16,type_b=f32,m=16,n=2105344,k=32,...)` (`ERR 0.004260 > 0.0005`),
  pre-existing and unrelated (f16/f32, not the Q8_0 kernel; filed as `TODO` #516).
- **Prefill performance** (`llama-bench -fa 1 -b 2048 -ub 2048 -p 2048 -n 0`, `ROCBLAS_USE_HIPBLASLT=0`,
  order baseline / patched / patched / baseline):
  - `radix` gfx1201 1 GPU: Qwen3.5-4B Q8_0 10,871.99 / 10,864.20 -> 11,742.62 / 11,743.77 t/s
    (**+8.0 %**); Qwen3.8-27B Q8_0 1,937.37 / 1,913.55 -> 2,051.39 / 2,031.32 t/s (**+6.0 %**).
  - `soar` 3x R9700: Qwen3.8-27B Q8_0 3-device `-sm tensor` 2,702.28 / 2,713.09 -> 2,818.03 / 2,817.86 t/s
    (**+4.1 %**, matching the contributor's +4.1 % on their NemoChonk Nano shape); 2-device `-sm tensor`
    2,793.84 / 2,785.36 -> 2,962.53 / 2,952.97 t/s (**+6.0 %**).
  - decode is unaffected by construction (the kernel is only eligible at T >= `mmb_q80_i8_min_t()` = 128;
    `MMB_Q80_CENSUS short_t=336` / MMB_I8 `short_t=1171` decline the decode/verify band).
- **Block 0006 MMB gates:** `gate-mmb-fp8.sh --skip-kld` PASS (default arm 108 chars `97799798a6b1`
  byte-identical to pre-amendment `BASELINE_CLI`, 0 `MMB_FP8_CENSUS`, FP8 mechanism/kill-switch order and
  short-prompt inert arms, GPU journal clean); `gate-mmb-i8.sh --skip-kld` PASS (13 passed / 3 skipped:
  default arm 2 repeats stable `f89b858b7fbd`, `I8=0` equal, matches pre-amendment `BASELINE_CLI`, 0
  `MMB_I8_CENSUS`, kill-switch order, single-GPU tensor arm).
- **Release/build checks:** `validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match,
  whitespace OK, closure 22 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved /
  0 new, hub churn 0, credit OK, numeric 119 rows, host-alloc clean); whole-set `all` builds rc 0 on
  gfx1201 (`radix`, `soar`), gfx1100 (`fingon`) and gfx1151 (`halo`); `check-shlib-symbols.sh` 16/16 on
  all three; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt, thirteen
  delivery tests); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0 on `soar` 3-GPU tensor q8_0 KV
  (TG 33.01 / 144.89 / 222.54 t/s); `gate-optional-build.sh` SKIP (0 optional); GPU journals clean on all
  three boxes.  Cross-arch coherence: gfx1100 (`fingon`, 9B Q8_0) `116 chars sha=0fcee4c7c9cb`; gfx1151
  (`halo`, 4B Q8_0) `111 chars sha=7e6229b260f6`.  The RDNA3 branch is unchanged old code (only the
  `#if` line becomes `#if defined(RDNA4)` + `#elif defined(RDNA3)` around the old body); not
  disassembly-compared here -- code review plus gfx1100/gfx1151 build, op subset and coherence.
- **Not run:** Windows/MSVC (the contributor's platform is Linux ROCm 10.2), NVIDIA/CUDA compile
  (RDNA4-only branch), gfx1200 silicon, and the contributor's NemoChonk Nano model file is not present on
  `soar` (validated on Qwen3.5-4B / Qwen3.8-27B Q8_0 instead, 1/2/3 GPUs).

## Polish and records

No arithmetic or formatting changes were needed: the submitted patch applied cleanly to the r739 tree
and built with no new warning.  Folded by `scripts/fold-into-blocks.py --fix-whitespace` onto r739
(`base` `2836c22f3`, old tip `86c1d4abd`, owner `0016` `ggml/src/ggml-cuda/mmb.cu`):
`make-patches.sh` / `make-release.sh --release v20-2836c22f3-r740`, release.json base `2836c22f3`,
tree `0718124f9345af92ed255714ba414b9e023f611e`, derived tip `7429c7795`.  Records:
`WORKLOG.md` 270102.009, `patches/README.md` 270102.009, `INVARIANTS.md` r740, `CONTRIBUTORS.md`
(PR #722, `register`), `MANIFESTS.md` current delivery + r740 row,
`benchmarks/2027-01-02-pr722-q80-gemm-rdna4.md`, `wip/CAMPAIGNS.md` banner.
