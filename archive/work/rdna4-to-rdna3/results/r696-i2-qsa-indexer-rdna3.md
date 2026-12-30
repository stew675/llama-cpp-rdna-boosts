# r696 — I2 Qwen4/Flash-Next QSA/indexer parity (completed, experimental)

Date: 2026-12-30.  Delivery tree: `v20-96585a55b-r696` (tree
`481d50543e0e91e83045d4ad649e5815958977f1`, derived tip `a44257902`, base `96585a55b`); patched
experimental build on `fingon` (gfx1100) and `halo` (gfx1151).  **Experimental only:** nothing folded/committed/
pushed/released; both boxes restored to clean r696 and rebuilt afterwards.

Patch: [`../patches/2026-12-30-i2-qsa-indexer-rdna3.diff`](../patches/2026-12-30-i2-qsa-indexer-rdna3.diff)
(sha256 `a4e9450468339e9af80fcd170371772ddf74fd8b1ebbe0efd9c151de6b31f535`, 3 files, +52/-29).  No new
env/option/block/TODO: every arm uses existing switches (`LLAMA_QSA_DENSE_SHORTCUT`,
`LLAMA_QSA_SCORE_WMMA[_MB]`, `GGML_CUDA_DISABLE_IDX_RELU_SUM`, `GGML_CUDA_LIGHTNING_INDEXER4_Q8`).

I2 is now complete — every open sub-item has a measured decision (implemented win or recorded close/refute).

## I2.1a — gfx1100 dense-shortcut policy: now always-QSA (win)

`qwen4exp.cpp`: on RDNA3 (gfx1100 and gfx1151) `LLAMA_QSA_DENSE_SHORTCUT` now defaults OFF (always-QSA
prefill), matching gfx1151's existing always-QSA policy; RDNA4 keeps the shortcut ON (its 2026-09-21 record).
The r692 QSA3 packed-WMMA prefill default is what made always-QSA win on gfx1100 too.  `=1` restores the
dense shortcut for A/B.

Qwen4 GSQ-RCO-IQ3_S fingon gfx1100, q8_0 KV, ub512, `-r 1`, 2 interleaved rounds, `-p 512,2048,4096,8192`:

| test | default (shortcut ON, t/s) | `LLAMA_QSA_DENSE_SHORTCUT=0` (t/s) | delta |
|---|---:|---:|---:|
| pp512 | 2718.92 | 2778.86 | **+2.20 %** |
| pp2048 | 3507.86 | 3665.64 | **+4.50 %** |
| pp4096 | 3754.86 | 3833.89 | **+2.10 %** |
| pp8192 | 3811.76 | 3872.66 | **+1.60 %** |

Log `r696-i2-qwen4-prefill-policy-ab.txt`.

* **Fidelity:** family-switch KLD gate, Qwen4 GSQ gfx1100, q8_0 KV, ctx 8192 chunks 10, pin
  `ROCBLAS_USE_HIPBLASLT=0`, `--ab "LLAMA_QSA_DENSE_SHORTCUT=1" --family-switch`: candidate
  **0.013591 mean KLD / 94.857 % same-top-p** vs same-kernel control **0.015227 / 94.554 %** (base PPL
  5.8611, control PPL 5.8692); over the absolute limits at this low-confidence point, but no worse than the
  control on both metrics — **PASS under `--allow-control-pass`** (`r696-i2-shortcut-kld-8192-pass.log`).
  Greedy text (prose, q8_0, `-n 16`) moves as a family switch: default `101 chars sha=0c2176f046ff`,
  `SHORTCUT=1` `97 chars sha=01bd36d716b0`; `LLAMA_QSA_SCORE_WMMA=0` chain `90 chars sha=705847fd24a5`.

## I2.1b — gfx1100 decode crossover: dense always confirmed (no change)

`qsa_dense_decode_until = 1<<62` (dense decode always) on gfx1100 re-measured against forced-sparse
(`LLAMA_QSA_DENSE_DECODE_UNTIL=0`) on Qwen4 GSQ gfx1100, q8_0 KV, 2 interleaved rounds, `-p 0 -d
8192,16384,32768,65536 -n 128`:

| depth | dense (t/s) | forced sparse (t/s) | dense margin |
|---|---:|---:|---:|
| 8192 | 139.16 | 120.21 | **+15.8 %** |
| 16384 | 136.32 | 118.38 | **+15.2 %** |
| 32768 | 132.13 | 112.54 | **+17.4 %** |
| 65536 | 123.37 | 105.96 | **+16.4 %** |

Dense wins at every depth; the gfx1100 `1<<62` policy stands (no crossover change).  Log
`r696-i2-qwen4-decode-crossover-ab.txt`.

## I2.3 — Qwen4 64 MiB fused-indexer threshold: auto always fused (win/parity)

`qwen4exp.cpp`: the auto `LLAMA_QSA_SCORE_WMMA` score-size threshold default changes from 64 MiB to 0
(always fused) on RDNA3_0.  The old 64 MiB threshold existed because the generic vec fused op was ~7 %
slower than the unfused chain there; since r696 the RDNA3_0 indexer4 WMMA default is ON and the packed QSA
prefill is default, so the fused op runs the tuned 4-head WMMA kernel.  `LLAMA_QSA_SCORE_WMMA_MB=N` still
sets a threshold (64 = old policy) and `LLAMA_QSA_SCORE_WMMA=0/1` still forces an arm.

Qwen4 GSQ gfx1100, q8_0 KV, ub512, 2 interleaved rounds, fused vs chain (shortcut OFF default, i.e. the
patched tree):

| test | chain (t/s) | fused (t/s) | delta |
|---|---:|---:|---:|
| pp512 | 3075.73 | 3100.39 | +0.80 % |
| pp2048 | 3824.97 | 3837.59 | +0.33 % |
| pp4096 | 3951.21 | 3943.45 | -0.20 % |
| pp8192 | 3963.08 | 3957.47 | -0.14 % |
| pp16384 | 3894.46 | 3890.55 | -0.10 % |
| pp32768 | 3785.59 | 3803.80 | **+0.48 %** |
| pp65536 | 3650.18 | 3672.47 | **+0.61 %** |

Logs `r696-i2-qwen4-prefill-patched-ab.txt`, `r696-i2-qwen4-deep-scorewmma-ab.txt`.  Fused is parity at
shallow/medium and +0.5..0.6 % at depth, and bounds the score reserve (issue #60).

* **Fidelity:** family-switch KLD gate, Qwen4 GSQ gfx1100, q8_0 KV, ctx 8192 chunks 10,
  `--ab "LLAMA_QSA_SCORE_WMMA=0" --family-switch`: candidate **0.013430 / 94.894 %** vs control
  **0.015209 / 94.545 %** (base PPL 5.8566, control PPL 5.8714); no worse than control on both metrics —
  **PASS under `--allow-control-pass`** (`r696-i2-scorewmma-kld-8192-pass.log`).

## I2.2 — `indexer_relu_sum` on gfx1100: exact, flat/slightly slower → closed via I2.3

Ported/validated the fusion on RDNA3_0 experimentally (temporary arch admission), and fixed the matcher so
it actually matches the L2a chain: the L2a relu was an in-place `view` of the `mul_mat` result, which
`ggml_can_fuse_subgraph_ext` rejects as an external view_src, so the fusion had stopped firing on the default
L2a chain even on gfx1151.  `qwen4exp.cpp` now emits a non-view `ggml_relu` before the reshape (the allocator
still reuses the single-child mul_mat buffer via `ggml_op_can_inplace(UNARY)`, so the issue #60 memory win
stays) and `indexer-score.cu` resolves the view root for both forms; verified IDX_RELU_SUM fires on gfx1100
and gfx1151 with `LLAMA_QSA_SCORE_WMMA=0` (`r696-i2-idx-relu-sum-*-census*.log`), and on halo gfx1151.

* **Exactness:** pin `LLAMA_QSA_SCORE_WMMA=0,ROCBLAS_USE_HIPBLASLT=0`, `--ab
  "GGML_CUDA_DISABLE_IDX_RELU_SUM=1"`: candidate **-0.000011 mean KLD / 100.000 % same-top-p** vs fusion-off
  (`r696-i2-idx-relu-sum-kld.log`) — PASS, and greedy text identical (`0c2176f046ff` default == relu-off).
* **A/B on gfx1100 (chain forced, 3 interleaved rounds):** fusion on vs off: pp512 **-0.95 %** (2659.54 vs
  2685.07), pp2048 **-0.71 %** (3581.44 vs 3607.07), pp4096 flat (+0.00 %, 3790.21 vs 3790.09).  Neutral to
  slightly slower, so **the RDNA3_0 arch admission was reverted** (RDNA3_5 keeps the fusion as before); this
  item is closed by I2.3: gfx1100's default prefill now runs the fused WMMA indexer, not the chain.

## I2.4 — RDNA3_5 q8 dense decode indexer (win, default ON in patch)

`nemochonk.cpp`: `q8_dense` decode/verify width (`tokens <= 8`) now admits RDNA3 (RDNA3_5 + RDNA3_0) via
`nemochonk_dev_rdna_wmma`, previously RDNA4-only; prefill `dense_parts` was already RDNA3.  Matches RDNA4's
decode indexer kernel and aligns RDNA3 decode with the WMMA4 indexer prefill already uses.  Disable via the
existing `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0`.

Halo gfx1151 NemoChonk GSQ-RCO-IQ3_S, GPU-resident, q8_0 KV, 2 interleaved rounds, `-p 0 -d 8192,32768 -n
128`:

| depth | filtered decode (old default, t/s) | dense q8 decode (t/s) | delta |
|---|---:|---:|---:|
| 8192 | 45.18 / 45.21 | 45.26 / 45.26 | +0.18 / +0.11 % |
| 32768 | 44.66 / 44.70 | 44.97 / 44.83 | +0.69 / +0.29 % |

(Old clean-build `LLAMA_NEMOCHONK_DECODE_INDEXER=0` vs default: `r696-i2-halo-nemo-gsq-decode-indexer-ab.txt`;
patched default vs `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0`:
`r696-i2-halo-nemo-gsq-decode-indexer-patched-ab.txt`.)

* **Fidelity:** decode-width family-switch KLD gate, NemoChonk GSQ halo, q8_0 KV, ctx 2560 (past the 2048
  top-k selection width so the indexer actually selects), chunks 1, `--ub 7 --control-ub 8`, pins
  `MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0`, `--ab "GGML_CUDA_LIGHTNING_INDEXER4_Q8=0"
  --family-switch`: candidate **0.000494 mean KLD / 99.531 % same-top-p** vs control **0.001977 / 98.124 %**
  (base PPL 6.0382, control PPL 6.0572) — **PASS absolute limits** (`r696-i2-q8decode-2560-kld-record.log`).
  (The shorter ctx-512 point was vacuous: n_kv < top_k skips the indexer; recorded in the log too.)
* **Text:** halo NemoChonk GSQ prose `-n 16` moves on a near-tie: new default `82 chars sha=5c2362c3baa6`,
  `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` `86 chars sha=03538c6bf922`; halo MXFP4 stays `03538c6bf922` both
  arms; fingon NemoChonk MXFP4/GSQ stay `03538c6bf922` both arms; shared-code anchors unchanged (Qwen4 halo
  `705847fd24a5`, Flash-Next halo `7a8734a9f1a6`).  Logs `r696-i2-halo-*-text-*.log`,
  `r696-i2-fingon-nemo-*-text-*.log`.

## Already-shipped / closed I2 sub-items (no new code)

* **Q8_0-key WMMA4 breadth** — admitted for RDNA3 in r696 (I5 B, blocks `0012`/`0014`/`0016`); Qwen4 pilot
  was flat and closed (README §S2); NemoChonk/Flash-Next anchors and KLD re-checked this session.
* **RDNA4 `qsa_indexer_gfx12_*` parity** — shipped r680; RDNA4 out of this campaign's scope.
* **Prefill pool / fused score (`LLAMA_QSA_PREFILL_POOL`)** — remains opt-in default OFF: r462 made it
  bit-identical (`-0.000000 / 100.000 %`) but throughput on the delivery shapes is flat; no change.

## Validation / hygiene

* `test-backend-ops -o LIGHTNING_INDEXER`: **374/374** on both boxes (`r696-i2-opmatrix-lightning-{fingon,halo}.txt`).
* Whole-set builds rc 0 on both boxes; `scripts/check-shlib-symbols.sh` 16/16 both; `scripts/check-gpu-faults.sh`
  clean both; both `~/llama.cpp` checkouts restored to clean r696 tree `481d50543e0e…` and rebuilt.
* Residual for promotion: family-switch KLD points for shortcut and fused-indexer are over the absolute limits
  at the 8192/10 point and pass via the §46 control calibration (candidate better on both metrics than the
  same-kernel reordering control); promotion records must carry those control numbers.  The halo NemoChonk GSQ
  greedy text near-tie move is recorded; width-purity/MTP arms were not re-run this session (decode arm change
  is RDNA3_5 NemoChonk only; KLD at the selected-context decode width passed absolute).
