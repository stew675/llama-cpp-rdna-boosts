# r556 — correctness audit A8: non-RDNA4 generic BF16 MMB dense reverts to opt-in

**Date** 2026-12-18.  **Boxes** `fingon` (gfx1100, RX 7900 XTX, 24 GiB), `halo` (gfx1151, Radeon 8060S,
124 GiB GTT), ROCm 10.2.0; `fingon`/`halo` source synced from the local r555 tree plus the block-`0006` A8
change.  **Tree** `ece748036456367d26483e1d558e72c5c44a596e` (derived tip `44bdd6682`), block `0006` amended,
blocks `0000`-`0005`, `0007`-`0019`, `0300` replayed strictly.

**Model of record** `/home/stew675/models/Qwen3.8-27B-Q5_0.gguf` on both boxes: a 27B Q5_0 GDN requant
(18 971 682 784 B = 18 082.32 MiB; 505 tensors Q5_0, `output.weight` Q6_K, the rest F32).
**Point:** `prompts/kld-corpus-35b-in-domain.txt` (sha256 `0818e79e012ed7e4...`), `-c 2048 --chunks 8 -ub 2048`,
1 device, `ROCBLAS_USE_HIPBLASLT=0`, base arm `GGML_CUDA_MMB=0` (stock MMQ), base PPL **2.5097**, base sha256
`1a152bba60004ceb19c602d676b2e0fa2c37f045219ec314436645385bee3b81` (identical on both boxes).

## 1. Confident-point exact-fallback A/B

The pre-fix r555 default (`mmb_dense_flag()` true on non-RDNA4, `mmb_dense_tmask()` `~0ull`) served every
quantized type through the generic BF16 dequantizing dense tile.  It fails the 0.005 / 98.0 % limits on both
gfx11 delivery arches; disabling the generic dense path restores the exact MMQ/BLAS chain.

| box / arm | mean KLD ± | same-top-p ± | verdict |
|---|---:|---:|---|
| gfx1100 (`fingon`), r555 default | **0.015982** | **96.848 %** | **FAIL** |
| gfx1151 (`halo`), r555 default | **0.015982** | **96.848 %** | **FAIL** |
| gfx1100, r556 default vs same-tree `GGML_CUDA_MMB=0` | **-0.000005** | **100.000 %** | **PASS** |
| gfx1151, r556 default vs same-tree `GGML_CUDA_MMB=0` | **-0.000005** | **100.000 %** | **PASS** |
| gfx1100, opt-in `GGML_CUDA_MMB_DENSE=1` vs base | **0.015982** | **96.848 %** | **FAIL** (recorded cost) |
| gfx1151, opt-in `GGML_CUDA_MMB_DENSE=1` vs base | **0.015982** | **96.848 %** | **FAIL** (recorded cost) |

The `-0.000005` mean is the residual F32 MMB path on the same tree (100.000 % same-top-p; the quantized dense
GEMMs are bit-identical to `MMB=0`); the opt-in arm reproduces the old default to the digit.  The r532 audit
also recorded the separate `Q6_K output.weight` residual at 0.002015 / 97.923 % on this mixed file when Q5_0
alone was routed to MMQ; disabling the whole generic dense path resolves that too.

## 2. Mechanism and text

* `GGML_CUDA_MMB_LOG=1` on the 27B Q5_0 point: the generic dense launch line (`MMB_DENSE ...`) count is **0**
  on the r556 default arm and **80** (the log cap) with `GGML_CUDA_MMB_DENSE=1`, on both boxes.
* Greedy text, same corpus prompt, `-n 16 --temp 0 --seed 42 --single-turn --no-display-prompt`:
  **595 chars sha=4851e9241294** on both boxes for default == `GGML_CUDA_MMB=0` == `GGML_CUDA_MMB_DENSE=1`
  (the divergence at this point does not flip a greedy near-tie).
* `test-backend-ops test -o MUL_MAT -p type_a=q5_0`: passed on both boxes, default and
  `GGML_CUDA_MMB_DENSE=1`.

## 3. Performance (the cost of restoring the default; opt-in keeps the old path)

`llama-bench -ngl 99 -fa 1 -p 512,2048,4096 -n 0 -b 2048 -ub 2048 -r 2 -t 8 --lazy-mode off`,
`ROCBLAS_USE_HIPBLASLT=0`, 1 device, two interleaved rounds (`0 1 1 0`); values are the mean of the two rounds.
Raw logs: `archive/work/rdna3-mmb-bf16-precision/logs/a8-perf-fingon.log` and `a8-perf-halo.log`.

| box | arm | pp512 (t/s) | pp2048 (t/s) | pp4096 (t/s) |
|---|---|---:|---:|---:|
| gfx1100 `fingon` | r556 default (exact) | 1217.95 | 1272.19 | 1259.23 |
| gfx1100 `fingon` | `GGML_CUDA_MMB_DENSE=1` (opt-in) | 1241.15 (+1.9 %) | 1318.52 (+3.6 %) | 1303.45 (+3.5 %) |
| gfx1151 `halo` | r556 default (exact) | 392.80 | 450.92 | 445.52 |
| gfx1151 `halo` | `GGML_CUDA_MMB_DENSE=1` (opt-in) | 510.84 (+30.0 %) | 487.08 (+8.0 %) | 484.05 (+8.7 %) |

This reproduces the r532 cost estimate (gfx1100 ~-3.5 %, gfx1151 -8.7..-19.8 %; the gfx1151 pp512 round here
reads a larger split).  The default is the exact MMQ/BLAS chain; the faster pre-S10 generic dense tile is
preserved behind `GGML_CUDA_MMB_DENSE=1` (and per type via `GGML_CUDA_MMB_DENSE_TYPES=<csv>`).

## 4. The fix

Block `0006`, `ggml/src/ggml-cuda/mmb.cu`:
* `mmb_dense_flag()` now returns false by default on every arch; `GGML_CUDA_MMB_DENSE=1` forces the generic
  dense path on (both quantized weights and BF16 dense weights), `=0` forces it off.
* `mmb_dense_tmask()` returns `0` on non-RDNA4 instead of `~0ull`, so `mmb_dense_type_ok()` no longer admits
  every quantized type while the dense flag is off.  RDNA4's set (`Q4_1`) is unchanged; the RDNA4 exact
  per-32 Q5_0/IQ3_S/Q8_0/IQ4_NL paths and the routed/HC paths are untouched.
* The source comments record the A8 debt and the opt-in switch.

## 5. Local RDNA4 checks (unchanged path)

`validate-set.sh` **PASS** (strict 21/21 fresh tarball, tree match, closure 0, syntax 66 == ratchet, credit
clean, rung 0 unexplained / 0 new); whole-set `all` build rc 0; canonical `gate-prefill-logits.sh`
**0.000017 / 99.922 %**; `gate-mmb-fp8.sh` PASS (default bit-identical, cost recorded; non-RDNA4 inertness arm
OWED on gfx1201); `gate-mmb-i8.sh` PASS (20 passed, 0 failed; non-RDNA4 inertness arm skipped on gfx1201);
`check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; GPU journal clean.  Logs:
`archive/work/rdna3-mmb-bf16-precision/logs/`.

## Reproduce

```bash
# pre-fix failure (r555 default vs the r531 MMB=0 base), on fingon or halo:
HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 ~/gate529/scripts/gate-prefill-logits.sh \
  --base-dir ~/gate529/base --model ~/models/Qwen3.8-27B-Q5_0.gguf \
  --ppl ~/llama-scratch/build-rocm/bin/llama-perplexity \
  --corpus ~/gate529/prompts/kld-corpus-35b-in-domain.txt --ctx 2048 --chunks 8 --ub 2048 --no-faults
# post-fix exact fallback (default vs same-tree MMB=0):
HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 ~/gate529/scripts/gate-prefill-logits.sh \
  --base-dir ~/gate529/base-a8 --model ~/models/Qwen3.8-27B-Q5_0.gguf \
  --ppl ~/llama-scratch/build-rocm/bin/llama-perplexity \
  --corpus ~/gate529/prompts/kld-corpus-35b-in-domain.txt --ctx 2048 --chunks 8 --ub 2048 \
  --ab "GGML_CUDA_MMB=0" --no-faults
# the opt-in arm reproduces the failure (add --candidate-env "GGML_CUDA_MMB_DENSE=1" to the second command)
# performance (always --lazy-mode off):
HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 ./build-rocm/bin/llama-bench \
  -m ~/models/Qwen3.8-27B-Q5_0.gguf -ngl 99 -fa 1 -p 512,2048,4096 -n 0 -b 2048 -ub 2048 -r 2 -t 8 --lazy-mode off
```

Record: `INVARIANTS.md` r556; `DIAGNOSTIC.md` §10.2/§10.3; `ENVIRONMENT.md` §10.2/§10.7/§10.8;
`patches/README.md` 261218.008; `WORKLOG.md` 261218.008;
`archive/work/correctness-audit-2026-12-15/RESOLUTION-A8.md`; `archive/work/rdna3-mmb-bf16-precision/`.
