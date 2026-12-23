# 2026-12-23 — PR #619: RDNA3_0 `iq4_nl` KV dequant in-register loader (r614)

**Change.**  `ggml_cuda_fattn_dequantize_iq4_nl_chunk()` (`ggml/src/ggml-cuda/fattn-common.cuh`,
block `0000`): on `RDNA3_0` (gfx1100-1103) read the 8-byte chunk with one 64-bit load and
map `kvalues_iq4nl` in registers with three `v_perm_b32` (entries biased by +128); `0x64:u`
as F16 is exact `1024+u`, subtract 1152 and multiply by the F16 scale.  `d*k` is exact in
FP32 (11 + 7 significant bits), so F16 and FP32 products round once from the same value.
All other architectures keep the scalar path.  Compile-time escape
`GGML_HIP_RDNA3_IQ4NL_SCALAR` (default OFF) restores the scalar loader; option declared in
`ggml/CMakeLists.txt` (`0000`), wired in `ggml/src/ggml-hip/CMakeLists.txt` (`0001`).

**Platform.**  Linux, gfx1100 (`fingon`, RX 7900 XTX, ROCm 10.2.0-gfx1100), build with
`GGML_CUDA_FA_QUANTS` including `iq4_nl-iq4_nl`; stock = r612 tree build saved beside the
patched build (`$ORIGIN` libs).  Models: Muse-Glimmer-1.5-30B-UD-Q4_K_XL (the PR's target,
copied to `fingon` for this review) and Qwen3.8-27B-Q5_0.

**Op matrix.**  `test-backend-ops test -o FLASH_ATTN_EXT`: **7967/7967 PASS** (patched;
filtered `type_K=iq4_nl` also PASS with `GGML_CUDA_FA_KV_NATIVE=0` staged).

**Prefill-logit gate.**  Glimmer Q4_K_XL, `--kv iq4_nl --ctx 512 --chunks 4`, pin
`GGML_CUDA_FA_STAGE_MAX_MB=1` (never stage, reaches the loader in prefill), base recorded
stock vs patched candidate: **mean KLD 0.000000 / same-top-p 100.000 %** (base PPL 6.3077).

**Width purity.**  `test-logits-width-probe KV=iq4_nl FA=1`: PASS, flat + boundary arms,
worst maxdiff 0 on Glimmer P=16384 (boundary 16636) and Qwen3.8-27B P=16384 — both stock
and patched.  Cross-build row-0 hashes differ at 16K (occupancy 10 -> 9, KV split changes
from ~8K tokens): the reduction-order class the PR documents, not a value mismatch.

**Performance.**  Interleaved stock / patched, 1 GPU, two processes per arm, `llama-bench`
`-ngl 99 -fa 1 -b 2048 -ub 512 -ctk iq4_nl -ctv iq4_nl`:

| arm | stock | patched | delta | PR claim |
|---|---:|---:|---:|---:|
| Glimmer Q4_K_XL tg128 @ d32768, default | 42.74 t/s | 43.40 t/s | **+1.5 %** | +1.5 % |
| Qwen3.8-27B Q5_0 tg128 @ d32768, default | 34.83 t/s | 36.54 t/s | **+4.9 %** | +6 % (IQ4_XS) |
| Glimmer pp32768, staging off | 1011.4 t/s | 1045.5 t/s | **+3.4 %** | +3 % |
| Qwen3.8-27B pp32768, staging off | 1020.5 t/s | 1060.5 t/s | **+3.9 %** | +3 % |
| Glimmer pp131072, staging off | 746.4 t/s | 813.4 t/s | **+9.0 %** | +10–12 % |

(Individual interleaved values: Glimmer tg 42.78/42.69 vs 43.41/43.39; Qwen tg
34.82/34.83 vs 36.54/36.53; Glimmer pp32k 1012.32/1010.39 vs 1045.91/1045.09; Qwen pp32k
1020.04/1020.87 vs 1060.12/1060.79; Glimmer pp131k 747.06/745.77 vs 813.78/812.92.)
The PR's Windows 11 / ROCm 10.3 arms remain the contributor's; these are the Linux/10.2
counterparts.
