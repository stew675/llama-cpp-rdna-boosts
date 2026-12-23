# RESOLUTION — PR #619, RDNA3_0 `iq4_nl` KV dequant in-register loader, promoted r614

**Status: PROMOTED (2026-12-23, r614).**  Contributor PR #619 (`@Radu0120`) adds one 28-line
change in `ggml/src/ggml-cuda/fattn-common.cuh`: on `RDNA3_0` (gfx1100-1103) the
`iq4_nl` KV dequant chunk reads the 8 bytes once, maps the 16-entry codebook in registers
with `v_perm_b32` (entries biased by +128) and converts `0x64:u` F16 halves (`1024+u`) so
the product rounds once from the same exact value; every other architecture keeps the scalar
loader.

**Assessment.**  Sound and accurate; the submission's claims reproduced on Linux gfx1100
(`fingon`, RX 7900 XTX, ROCm 10.2) on the merged r614 tree.  The patch is folded into block
`0000` (the only block that touches `fattn-common.cuh`; the CMake option in `0000`, wiring in
`0001`).  A compile-time reproducibility escape `GGML_HIP_RDNA3_IQ4NL_SCALAR` (default OFF)
was added per the maintainer's approval and the existing RDNA3_0 text-moving-escape pattern.
No new block, env var or CLI option; `scripts/gate-rdna3-text-escapes.sh` gained the third
arm (`--arm iq4nl` / `--arm all`) and `--kv`/`--ctx` for the deep `iq4_nl` text arm.

**Validation on gfx1100 (Linux, ROCm 10.2, ROCm 10.2.0-gfx1100 build with `iq4_nl-iq4_nl`
compiled in; patched vs stock r612 bin):**
- `test-backend-ops -o FLASH_ATTN_EXT`: **7967/7967 PASS** (5-pair carrier build); filtered
  `type_K=iq4_nl` PASS default native and `GGML_CUDA_FA_KV_NATIVE=0` staged.
- `gate-prefill-logits.sh` on Muse-Glimmer Q4_K_XL, `--kv iq4_nl --ctx 512 --chunks 4`,
  `GGML_CUDA_FA_STAGE_MAX_MB=1` pin, stock base vs patched: **0.000000 / 100.000 %**
  (base PPL 6.3077).
- `test-logits-width-probe KV=iq4_nl FA=1`: PASS (flat + boundary, worst maxdiff 0) on
  Glimmer P=16384 (and 16636 boundary) and Qwen3.8-27B P=16384, **both stock and patched**.
  Cross-build row-0 hashes differ at 16K (occupancy 10 -> 9 changes the KV split from ~8K
  tokens; a reduction-order class, not a value mismatch).
- `llama-bench` interleaved (Glimmer Q4_K_XL / Qwen3.8-27B Q5_0, `-b 2048 -ub 512 -fa 1
  -ctk iq4_nl -ctv iq4_nl`): tg128 @ d32768 default Glimmer 42.74 -> 43.40 t/s (+1.5 %);
  Qwen3.8-27B 34.83 -> 36.54 (+4.9 %); pp32768 staging off Glimmer 1011.4 -> 1045.5
  (+3.4 %), Qwen3.8-27B 1020.5 -> 1060.5 (+3.9 %); pp131072 staging off Glimmer
  746.4 -> 813.4 (+9.0 %).

**Submission files** (preserved here verbatim from the PR branch): `README.md`,
`0001-ggml-cuda-fattn-decode-iq4_nl-K-V-8-values-at-a-time.patch`, `logs/checks-r610.log`,
`logs/speed-r607.log`, `logs/speed-r610.log`.

Record: `WORKLOG.md` 261223.020; `patches/README.md` 261223.020; `INVARIANTS.md` r614;
`GREEDY-PURITY.md` §128; `benchmarks/2026-12-23-pr619-fa-rdna3-iq4nl-loader.md`;
`CONTRIBUTORS.md`; `ENVIRONMENT.md` §14 / `DIAGNOSTIC.md` §14; `scripts/gate-rdna3-text-escapes.sh`;
blocks `0000` + `0001`; release `v20-6a72ead81-r614`.
