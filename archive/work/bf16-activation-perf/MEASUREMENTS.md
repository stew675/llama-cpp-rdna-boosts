# bf16-activation-perf — measurements, reproduction commands, source anchors

All numbers here were measured on the primary box (1x R9700 `gfx1201`, 32 GiB, Ryzen 7 9800X3D, ROCm
10.2.0-gfx120X) on delivery tree `4fbec3d1b25622abccd002c1efd741ed3096a3dc` (`v20-96585a55b-r679`, build 13762,
fork tip `f58c12792`).  They are baseline evidence for this campaign, not delivery results.

---

## 1. Server benchmark: Qwen4-35B-A3B GSQ-RCO-IQ3_S `runme`

Model dir: `/llm/models/Qwen4/35B-A3B/GSQ-RCO-IQ3_S/`
(`Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf`, `Qwen4-35B-A3B-ngram-Q8_0.gguf` as `--ple`,
`mmproj-Qwen4-35B-A3B-BF16.gguf`).  Server flags follow the directory `runme` exactly except port/host/ctx as
shown; target and MTP draft both resolve BF16 on the BF16 arm (two `resolve_act_type: act_type = bf16` INFO lines).

Standalone arm loop used (run from the model directory; high ports because 8033-8039 are held by the slot
proxy; kill any old server first because two 38 GB loads on a 32 GiB card OOM):

```bash
cd /llm/models/Qwen4/35B-A3B/GSQ-RCO-IQ3_S
# port 18038 for f32, 18039 for bf16; pass --act-type bf16 only on bf16
HIP_VISIBLE_DEVICES=0 /home/stew675/llama.cpp/build-rocm/bin/llama-server \
  --alias Qwen4 --model Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  --fit off --top-k 20 --port 18038 --threads 15 --parallel 1 \
  --top-p 0.95 --min-p 0.001 --verbosity 4 --host 127.0.0.1 --cpu-strict 1 --predict 98304 \
  --cpu-range 1-15 --threads-http 4 --load-mode dio --cache-ram 0 --ctx-size 65536 \
  --flash-attn auto --temperature 1.0 --batch-size 4096 --ubatch-size 4096 --n-gpu-layers all \
  --no-kv-unified --cache-type-k q8_0 --cache-type-v q8_0 --ctx-checkpoints 64 \
  --reasoning-preserve --checkpoint-min-step 4096 --reasoning-budget 32768 --lazy-mode off \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-mtp-vocab 65535 \
  --ple Qwen4-35B-A3B-ngram-Q8_0.gguf [--act-type bf16] \
  --mmproj mmproj-Qwen4-35B-A3B-BF16.gguf
```

Requests: a decode prompt (`"The capital of France is"`, `n_predict: 128`, `temperature: 0`, `seed: 42`) and a
3999-token prompt (`400 x "The quick brown fox jumps over the lazy dog."`, `n_predict: 1`).  Timings from the
server's `slot print_timing` lines:

| arm | prompt eval 3999 tok | decode 128 tok (with draft-mtp) | output |
|---|---:|---:|---|
| F32 (default) | 3410.94 t/s | 186.85 t/s | `' Paris. The capital'` / long `' The quick brown fox'` |
| `--act-type bf16` | 2675.30 t/s (**-21.6 %**) | 95.07 t/s (**-49.1 %**) | same short/long text |

`GGML_CUDA_MMB=0` controls on the same server (isolates MMB, not the whole BF16 gap):

| arm | prompt eval 3999 tok | decode 128 tok |
|---|---:|---:|
| F32 default | 3410.94 t/s | 186.85 t/s |
| F32 `GGML_CUDA_MMB=0` | 3201.42 t/s (-6.1 %) | 187.10 t/s (~flat) |
| BF16 default | 2675.30 t/s (-21.6 %) | 95.07 t/s (-49.1 %) |
| BF16 `GGML_CUDA_MMB=0` | 2615.99 t/s (-23.3 %) | 95.42 t/s (-48.9 %) |

Also observed: `resolve_act_type` logs `act_type = bf16` once for the target context and once for the MTP draft
context (0 declines) on the BF16 arm; draft acceptance lines are present on both arms.  Default F32 arm prints no
`act_type` line because `resolve_act_type()` returns early for F32.

## 2. Small dense control: Qwen3.5-4B Q8_0 `llama-bench`

```bash
cd ~/llama.cpp
HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/llama-bench \
  -m /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf \
  -ngl 99 -p 512 -n 64 -r 2 -at f32,bf16
```

| type_act | pp512 | tg64 |
|---|---:|---:|
| f32 | 9955.02 t/s | 106.89 t/s |
| bf16 | 7893.41 t/s (**-20.7 %**) | 92.62 t/s (**-13.4 %**) |

This shows the regression is not qwen4exp-specific / not only the fused HC path: the core matmul/convert/fusion
layers alone cost ~21 % prefill and ~13 % decode on a plain qwen35 dense model.

## 3. Kernel profile: F32 vs BF16 on Qwen4

Run (one arm; same command with/without `--act-type bf16` for F32/BF16).  Output is a SQLite DB
`<dir>/<name>_results.db` with a `kernels` view (`name`, `duration` in ns, `grid_x`, ...).

```bash
cd /llm/models/Qwen4/35B-A3B/GSQ-RCO-IQ3_S
HIP_VISIBLE_DEVICES=0 rocprofv3 --kernel-trace -d /tmp/prof_bf16 -o bf16 -- \
  /home/stew675/llama.cpp/build-rocm/bin/llama-cli \
  --model Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  --ple Qwen4-35B-A3B-ngram-Q8_0.gguf \
  -ngl 99 -c 4096 -b 512 -ub 512 --flash-attn auto \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  -p "The capital of France is" -n 8 --temp 0 --seed 42 --single-turn --no-display-prompt \
  --act-type bf16
```

(The F32 run is identical minus `--act-type bf16`.)

Aggregate over all kernels in each run (prompt 5 tokens + 8 generated tokens; same flags):

| metric | F32 | BF16 |
|---|---:|---:|
| total kernel dispatches | 12,731 | **38,123** |
| sum of kernel durations | 148.49 ms | **196.33 ms** |

Grouped by kernel family (time / launches; truncated template names collapsed):

| family | F32 | BF16 |
|---|---:|---:|
| `mul_mat_vec_q_moe` | 49.68 ms / 956 | 49.67 ms / 1,424 |
| `mul_mat_vec_q_ksplit` | 37.43 ms / 1,768 | **60.28 ms / 3,738** |
| `hc_mix_down_dots_exact` | 10.24 ms / 800 | — |
| `mul_mat_vec_f` | 6.74 ms / 700 | 8.17 ms / 1,290 |
| `mul_mat_q` | 5.51 ms / 424 | 5.31 ms / 424 |
| `hc_mix_combine_rms_gamma_q8` | 4.63 ms / 780 | — |
| `topk_moe_cuda` | 4.53 ms / 478 | 4.06 ms / 478 |
| `mul_mat_q_few_wmma_wide` | 3.89 ms / 128 | 3.75 ms / 128 |
| `gated_delta_net_cuda` | 3.42 ms / 360 | 2.93 ms / 360 |
| `hc_mix_up_collapse_q8_exact` | 2.66 ms / 800 | — |
| `quantize_q8_1` | 1.79 ms / 714 | 6.16 ms / 3,874 |
| `k_bin_bcast` | 1.27 ms / 459 | **12.95 ms / 5,544** |
| `rms_norm_f32` | 1.15 ms / 254 | **6.79 ms / 2,064** |
| `scale_f32` | 0.32 ms / 170 | **4.01 ms / 2,616** |
| `convert_unary_cont_vec4<float,bf16>` | — | **8.26 ms / 6,024** |
| `unary_op_kernel` (+ strided) | ~0.69 ms / ~290 | **~4.96 ms / ~2,943** |
| `dsv4_hc_pre*` | 0.57 ms / 158 | 2.39 ms / 948 |

Key observations:
* BF16 launches ~3x as many kernels.  The `convert_unary_cont_vec4<float,bf16>` launches are the per-matmul
  cast from `ggml_cuda_mul_mat_via_type` (the wrapper at `mm.cu:1154-1163` / `1357-1363`).
* `mul_mat_vec_q_ksplit` time rises ~61 % and launches ~2.1x: dense/shared/ksplit MUL_MATs lose the F32 fused
  pair/epilogue path and run as separate plain matmuls.
* `mul_mat_vec_q_moe` total time is roughly flat despite 1.5x launches (BF16 output bytes help some), but its
  fusions are still disabled (`mul_mat_vec_q_moe<..., false>` vs F32 `<..., true>`).
* The huge `k_bin_bcast`, `rms_norm_f32`, `scale_f32`, `unary` increases are the unfused qwen4exp HC chain
  (`fused_ok` false when `x->type != F32`), replacing the fused `hc_mix_*` kernels that are present only in F32.
* `quantize_q8_1` increases 3.4x in launches/time under BF16: more separate matmul consumers re-quantizing
  BF16 `src1` because fused/pre-filled Q8_1 producer paths declined.

Source anchors for the profile (r679 tree `f58c12792`, file/line as of that commit):

```text
mm.cu:1154-1163   BF16 dst wrapper -> ggml_cuda_mul_mat_via_type(..., F32)
mm.cu:1357-1363   same wrapper in ggml_cuda_mul_mat_id
mm.cu:559         ggml_cuda_mul_mat_via_type (F32 temp + to_bf16 conversion)
mm.cu:722-725     ggml_cuda_should_fuse_mul_mat rejects non-F32 up/gate/glu
mm.cu:1190/1318/884/975  F32-only destination/route checks
mmvq.cu:2783      ggml_cuda_mul_mat_vec_q asserts dst F32
mmvq.cu:2829      fusion->shared_dst F32 assert
mmvq.cu:3068      x2_half path requires dst F32
mmvq.cu:4804-4825 ggml_cuda_should_fuse_mul_mat_vec_q requires src1 F32 && dst F32
mmvq-ksplit-body.inc:365/367/449/451  float dst stores
mmvq-moe.cu:79/275/293/474  float * dst / zero / stores; fusion paths F32
mmq.cu:587        ggml_cuda_mul_mat_q asserts dst F32
mmq.cuh:21-29,77,224-254,376-378,420,746  F32-only write_back pointers/helpers
mmvf.cu:1234/1390 assert dst F32 (src1 BF16 allowed for BF16/FP8 weights)
mmq-few.cu:1603/1647/1913  assert / predicate dst F32
mmid.cuh:28-38 + mmid.cu:145  float * zeroing of skipped MUL_MAT_ID slots
moe-weighted-reduction.cu:288 assert dst F32; BF16 out kernels at :96/:139/:180 may not be wired
mmb.cu:8336       ggml_cuda_mmb_supported_mm requires src1 F32 && dst F32 (generic path)
mmb.cu:8456       ggml_cuda_mmb_supported_mmid requires src1 F32 && dst F32
mmb.cu:2222-2427/5436/5508/9544/9576  F32 src1/dst checks in MMB/i8/fp8/dense-GLU helpers
ggml-cuda-try-fuse.cu:142-163  ggml_cuda_should_fuse_mul_mat_vec_f requires src1 F32
ggml-cuda-try-fuse.cu:262,281,367-368,1830-1841,2462  F32-only graph fusion predicates
src/models/qwen4exp.cpp:1162  fused_ok requires x->type == F32
hc-mix.cu:2179-2190  ggml_cuda_op_hc_mix_bf16 asserts F32 x/dst (BF16 weights only)
hc-mix.cu:2364/2953/3098  Q8 HC mix/combine/HC_COMBINE_MIX F32 asserts
src/llama-context.cpp:1859-2004  resolve_act_type probe/decision and log line
scripts/numeric-defaults.tsv:74  r675-act-type-bf16 opt-in numeric row (KLD 0.000783 / 98.696 %)
```

## 4. Upstream baseline reference

Upstream PR #33975 (`fa786e7e9`, the re-base point) sits on top of upstream #33024 (`77e37107f`,
"let MUL_MAT and MUL_MAT_ID write a BF16 result (CPU, CUDA)"), which already implements native BF16 result
write-back for CUDA kernels (`ggml_cuda_mmq_write_back_*` templated by `type_dst`, cast-templated MMVQ/MMVF/MMQ-few
stores, BF16 skipped-slot zeroing in `mmid`, `ggml_cuda_cublas_preferred_type`, etc.).  The delivery's r675 union
replaced that native path with the `via_type(F32)` wrappers and F32-only kernel asserts because the delivery's
rewritten kernels had not been updated to write BF16.  The current tree still carries helpers such as
`ggml_cuda_cast` / `ggml_cuda_float_type_t` in `ggml/src/ggml-cuda/convert.cuh`, and some BF16-capable pieces in
`quantize.cu` / `moe-weighted-reduction.cu` / `mmvf.cu` (src1 only), so this is a port/adaptation of an existing
pattern, not a new design.

PR #33975's own tables (NVIDIA hardware, not RDNA): Qwen4-35B-A3B UD-Q4_K_M prefill +35.9 % (DGX Spark) / +7.6 %
(RTX 5090), decode -0.4 % / -0.7 %; NVFP4 models up to +53.5 % prefill.  It also notes the GDN decode fusions need
the separate BF16 decode-fusion support (#34787) else decode drops ~5-6 % on those models.  This reinforces that
decode parity is the realistic BF16 target, and the delivery's -49 % decode is an implementation regression.

## 5. Practical test hygiene for this campaign

* Always pin `HIP_VISIBLE_DEVICES=0` for these one-card tests (the 9950X3D iGPU is enumerated and would be picked
  by unpinned tensor splits; the runme uses GPU 0).
* Use high ports (`18038`/`18039`) for standalone servers; `8033`-`8039` are bound by the local `llama-slot-proxy`.
* Wait for the old server PID to exit (or kill it) before starting the next 38 GB arm; a lingering server leaves
  ~10 GB free and the next load fails with an OOM at model load (not a code defect).
* Long model load with `--load-mode dio` takes ~10 s; server `listening on` is the readiness marker.
* For fresh-process comparisons use `ROCBLAS_USE_HIPBLASLT=0` on that run only (`INVARIANTS.md` §44); for
  correctness text comparisons use same-seed greedy (`temperature 0`, `seed 42`), and for BF16 use KLD/text against
  the F32 base rather than requiring bit-identity (BF16 is a numeric arm by design; `r675-act-type-bf16` KLD
  0.000783 / 98.696 % is the recorded opt-in point).

---

## 6. Session checkpoint 2026-12-28 (campaign branch `bf16-act-perf` in `~/llama.cpp`)

Base: `dc4e2bfc4` (r684, tree `f4c5770791f208be505f9009efb1f0f67ad87397`).  Campaign commit `7a625fefe` on local
branch `bf16-act-perf` (never pushed; delivery `patches/` untouched).  Build `dc4e2bfc4` + campaign diff.

Landed on the campaign branch:
* Removed the top-level `ggml_cuda_mul_mat_via_type(..., F32)` wrapper for matmul routes with native BF16 result
  support; TQ/cuBLAS/MMF/F32-weight MMB paths keep the F32-temp fallback.
* Native BF16 destination stores (runtime `type_dst`): `mul_mat_vec_q_ksplit` + ksplit variants/cat2/router,
  `mul_mat_vec_q` (non-ksplit), `mul_mat_vec_q_moe`, `mul_mat_q` (tile/routed-compact/stream-k fixup),
  `mul_mat_vec_f` + `_vb`, `mmid` skipped-slot zeroing, MMQ mmid helper writes.
* BF16 epilogue/fusion support in MMVQ/MMVF: typed destination store (including `shared_dst`, `cat_dst`,
  `dst_gate`), typed F32/BF16 `x_bias` load, BF16 `src1` accepted by the fused MMVQ/MMVF predicates; MMQ/MMQ-few
  fusions still decline BF16.
* MMB: generic quantized dense tile accepts BF16 `src1` directly as `xhp` (no conversion kernel) and BF16
  `dst` via `Dh`/`store_f32=false`.  The i8/fp8/q80/iq4nl/q50/iq3s/kquant exact helpers were left F32-only: their
  launch paths write `(float *) dst->data` only (a blanket predicate relaxation crashed Qwen4 Q4_K_M with an
  agent memory-aperture fault; reverted).
* Removed MMQ routed-expert alternate kernels from BF16 (`mmq-moe-kq-f16`, `mkq_mode`); guarded the norm->Q8_1
  producer fusion to F32 norm output (it had aborted on BF16).

Measured on gfx1201 (`llama-bench`, 1 R9700, `-ngl 99`, `-r 1..3`; box jitter was high on some runs):

| model / test | F32 | BF16 (before this session, r684) | BF16 (campaign `7a625fefe`) |
|---|---:|---:|---:|
| Qwen3.5-4B Q8_0 pp512 | ~8.0-9.2k t/s | ~7.2k t/s | ~8.4k t/s (`8415` / `8498`) |
| Qwen3.5-4B Q8_0 tg64 | ~108 t/s | ~90.6 t/s | ~102.6 t/s |
| Qwen4-35B-A3B Q4_K_M pp512 | 3695 t/s | n/a (not measured) | 2991 t/s |
| Qwen4-35B-A3B Q4_K_M tg32 | 96.2 t/s | n/a | 57.4 t/s |

Kernel profile (`rocprofv3`, short prompt, 4B 5-token prompt + 8 generated tokens): BF16 total kernel time
**120.3 ms** vs F32 **130.6 ms** (was 155.2 ms / 19,866 launches before the session; now 7,955 vs F32 5,574
launches).  `convert_unary_cont_vec4<float,bf16>` is gone.  Default F32 coherence output on Qwen3.5-4B is unchanged
and the same text was read for F32 / BF16 / BF16 `MMB=0`.

Qwen4 Q4_K_M profile still shows the largest remaining BF16 gap: total kernel time 172.5 ms / 19,866 launches vs
F32 143.1 ms / 9,183 launches.  Remaining costs are the unfused qwen4exp HC chain (no `hc_mix_*` under BF16;
`scale_f32` 1736, `k_bin_bcast` 1248, extra `quantize_q8_1` 1781 launches), some dense MMVQ fusions still not
firing under BF16 (plain `ksplit` 375 vs 255), and the exact dense MMB paths (q80/i8/kquant) still F32-only.

Next steps:
1. qwen4exp fused HC mixer/combine BF16 streams (the single largest Qwen4 decode item).
2. Extend MMB exact dense helpers (q80/i8/q50/kquant/iq4nl/iq3s) to BF16 input/output, or enable the generic
   quantized BF16 tile on RDNA4 for those types with KLD evidence.
3. Close remaining MMVQ/MMVF/MMQ fusion stand-downs under BF16 (bias pair, MoE down/MWR fold, MMQ dense GLU).
4. Then run the campaign gates: `test-backend-ops` BF16 op matrix, `gate-prefill-logits.sh
   --candidate-env LLAMA_ARG_ACT_TYPE=bf16`, default F32 KLD/coherence bit-identity, MTP four-axis / server
   runme, and cross-arch gfx1100 (`ssh fingon`) + gfx1151 (`ssh halo`).


---

## 7. Session checkpoint 2026-12-28, second unit (campaign branch `bf16-act-perf` commit `5a354f4a3`)

Base remains `dc4e2bfc4` (r684, tree `f4c5770791f208be505f9009efb1f0f67ad87397`); `5a354f4a3` is local-only in
`~/llama.cpp` (never pushed; delivery `patches/`, `release.json` and block structure untouched).  Build
`dc4e2bfc4` + campaign diff.

Landed in this unit:
* **BF16-stream fused HC mixer/combine.**  `ggml_hc_mix` / `ggml_hc_combine` (`ggml.c`) now accept BF16 streams
  and return BF16 (F32 path unchanged); `src/models/qwen4exp.cpp` allows the fused path for BF16 x/residual via a
  device/shape capability probe (`hc_mix_stream_supported` / `hc_combine_stream_supported`) and uses the result
  type's row size for the mixed/inject views.
* **BF16-weight HC kernels** (`hc-mix.cu`): templated on stream type `T`; `hc_mix_rms_gamma_quant`,
  `hc_mix_combine_rms_gamma`, `hc_mix_bf16_down_inject`, `hc_mix_bf16_up_collapse{,_2}` and `hc_combine_kernel`
  replay the unfused chain's BF16 boundary roundings (norm+mul BF16, matmul dst BF16, scale/silu BF16, inject
  BF16, gate/xn BF16, combine `2*sigmoid` and separate MUL/ADD BF16 roundings).
* **Q8_0/Q6_K-up HC exact path** (`hc-mix.cu`): `hc_mix_combine_rms_gamma_q8`, `hc_mix_down_dots_exact`,
  `hc_mix_quant_v_exact`, `hc_mix_up_collapse_q8_exact` are typed and round at the same chain boundaries; a
  dedicated `ggml_cuda_op_hc_mix_q8_bf16` serves the exact Qwen4/Flash-Next shapes (hc 4, low rank 256/320,
  nt <= 8, RDNA3/4 exact dots) with the same combine+mix fusion and Q8_1 epilogue.  `ggml_cuda.cu` supports_op
  admits BF16-stream HC_MIX only for BF16 weights or those exact Q8/Q6_K shapes on RDNA3/4 and BF16 HC_COMBINE
  for any supported device; CPU `supports_op` rejects BF16 HC ops (CPU reference stays F32).
* **Shared-expert gate fusion on BF16 streams**: added `ggml_cuda_sigmoid_mul_add_fusable_bf16` and
  `sigmoid_mul_add_bf16` (F32 gate/sigmoid, BF16 x/y/add; MUL rounded to BF16 then ADD rounded to BF16).  The
  MMVF shared-gate arm remains F32-only.
* **Other qwen4exp BF16 scopes checked**: QSA indexer/selection and PLE are F32 by design
  (`qwen4exp_compute_type(F32)`); GDN beta/alpha/gate stay F32; `build_mul_act` r679 fix intact.  The GDN
  norm-gate fusion (`ggml_cuda_gdn_norm_gate_match`, requires F32 norm/z/mul) and narrow per-head norms remain
  F32-only and are the next major BF16 decode item; `build_norm_gated` under BF16 streams still splits into
  norm + sigmoid + mul.

Measured on gfx1201 (1x R9700, `-ngl 99`, Qwen4-35B-A3B Q4_K_M `llama-bench -p 512 -n 32 -r 2 -at f32,bf16`):

| arm | pp512 t/s | tg32 t/s |
|---|---:|---:|
| F32 default | 3870.9 ± 34.0 | 96.88 ± 1.82 |
| F32 `LLAMA_FUSED_HC_MIX=0` (price control) | 3785.0 ± 28.5 | 73.04 ± 1.30 |
| BF16 before this unit (`7a625fefe` build) | 3046.4 ± 21.6 | 60.75 ± 1.23 |
| BF16 after BF16 fused HC | 3058.8 ± 10.2 | 71.83 ± 0.27 |
| BF16 after shared-expert gate fusion (`5a354f4a3`) | 3097.6 ± 2.8 | 77.59 ± 2.87 |

F32 price control: fused HC is worth ~+24.8 % tg32 on F32.  BF16 tg32 is +27.7 % over the unit-start value and
still ~20 % below F32; prefill is ~80 % of F32.

Correctness / census checks (all on gfx1201, no GPU faults):
* `GGML_CUDA_HC_UP_CENSUS=1` on Q4_K_M BF16 shows both fused paths firing: `up=bf16-lowrank256` (FFN BF16-weight
  HC) and `up=bf16stream-rows` (attention Q8_0 HC) at nt = 1, 2, 4.
* Q4_K_M seed-42 greedy text (`The capital of France is`, n=16, temp 0, no `-lv`): BF16 fused HC == BF16
  `LLAMA_FUSED_HC_MIX=0` == BF16 `GGML_CUDA_FUSE_SIGMOID_MUL_ADD=0` (`86 chars sha=c5df6febf0a7`); F32 default
  reads `88 chars sha=21760620d4ab` before and after the shared-expert change.
* Default F32 coherence Qwen3.5-4B Q8_0 n24 seed 42: `111 chars sha=7e6229b260f6` on 1 GPU (`-sm layer`) and
  3 GPUs (`0,1,2 -sm tensor`), unchanged.

Kernel profile (`rocprofv3 --kernel-trace`, Qwen4 Q4_K_M, 5-token prompt + 8 generated tokens, same flags as §3):
BF16 after the shared-expert fusion is **18,324 launches / 199.4 ms** (was 19,260 / 199.1 ms before that fusion;
F32 reference this build 12,277 / 194.0 ms).  `sigmoid_mul_add_bf16` appears 468x (0.86 ms).  Remaining BF16-vs-F32
launch gaps: `k_bin_bcast` 1332 vs 459, `rms_norm_f32` 1196 vs 176, `quantize_q8_1` 1085 vs 568,
`mul_mat_vec_f` 1026 vs 436, `scale_f32<bf16>` 812, `cpy_scalar_contiguous` 612, `unary_op_kernel(_strided)` 500.
HC fused kernels are present in both and roughly match (BF16-weight `hc_mix_bf16_*` 566 + 566, combine 488; Q8
path `hc_mix_down_dots_exact` 400, `hc_mix_up_collapse_q8_exact` 400, `hc_mix_combine_rms_gamma_q8` 380).
One follow-up: BF16 `hc_mix_up_collapse_q8_exact` reads 3.20 ms vs F32 1.42 ms for the same 400 launches --
likely register pressure from the templated BF16 rounding/store path.

Next steps for the campaign:
1. Extend GDN norm-gate (`ggml_cuda_gdn_norm_gate_match`), narrow per-head norm+Q8_1 producer fusions, and the
   remaining BF16 elementwise/MUL fusions (the profile's `rms_norm_f32` / `scale_f32<bf16>` / `k_bin_bcast` /
   `quantize_q8_1` deltas).
2. Exact dense MMB BF16 in/out for q80/i8/q50/kquant/iq4nl/iq3s, or enable the generic quantized BF16 tile on
   RDNA4 with KLD evidence.
3. MMQ/MMQ-few dense/routed fusion stand-downs under BF16, MoE down/MWR fold, then the full campaign gates
   (`test-backend-ops`, `gate-prefill-logits.sh --candidate-env LLAMA_ARG_ACT_TYPE=bf16`, MTP four-axis/server
   runme, cross-arch gfx1100/gfx1151).


---

## 8. Session checkpoint 2026-12-28, third unit (campaign branch `bf16-act-perf` commit `337738db3`)

Base remains `dc4e2bfc4` (r684, tree `f4c5770791f208be505f9009efb1f0f67ad87397`); `337738db3` is local-only in
`~/llama.cpp` (never pushed; delivery `patches/`, `release.json` and block structure untouched).  Backup patch
`wip/bf16-activation-perf/patches/0003-bf16-act-perf-BF16-GDN-decode-fusions-q-k-l2-norm-pa.patch` restores it on top
of 0001/0002 (verified: tree `6774ddfe932e1b59eb35e00afff3e44ab165e06d`).

Landed in this unit (all three are bit-identical to the unfused BF16 chain they replace):
* **BF16 GDN q/k l2-norm pair** (`norm.cu`, `ggml-cuda-try-fuse.cu`): `rms_norm_scale_pair_typed<T>` and
  `rms_norm_scale_typed<T>` with BF16 dispatch.  For BF16 the RMS_NORM output is rounded to BF16 before the SCALE,
  matching the separate `rms_norm_f32<bf16>` + `scale_f32<bf16>` chain (the F32 path keeps its existing launch).
  The `RMS_NORM + SCALE` can_fuse rule and the pair matcher accept BF16 streams of matching type.  This removes the
  720 `rms_norm_f32<bf16,32,4,false,false,false>` launches and 720 of the 800 `scale_f32<bf16>` launches (replaced by
  360 `rms_norm_scale_pair_typed<256,bf16>`).
* **BF16 merged gate/beta projection** (`mmvf.cu`, `mmvq.cu`): `ggml_cuda_gate_beta_merged_try_fuse` accepts a BF16
  `y` activation on BF16 `ssm_beta_alpha` weights (`T_y = nv_bfloat16` in `mul_mat_vec_f`'s `gate_beta` instance; the
  kernel's BF16 dot loop and `mmvf_op_sigmoid` / `softplus*ssm_a` epilogue match the plain BF16 matmul + alpha/beta
  chain bits).  The `gdn_conv_gate_beta` defer path stays F32-only (the delivery conv kernel is F32).  The
  `GGML_CUDA_FUSE_GATE_BETA_MERGED=0` kill switch under BF16 also re-enables upstream's GDN prologue gather on
  qwen4exp (whose vec-grouped BF16 norm is not the unfused scalar chain), so A/B the BF16 kernel with a BF16-only
  switch, not that structural one.
* **BF16 GDN output norm-gate** (`unary.cu`, `ggml-cuda-try-fuse.cu`): `ggml_cuda_gdn_norm_gate_bf16_try_fuse` matches
  the BF16 gate-first order (`UNARY(gate)` ... `RMS_NORM -> MUL(w) -> MUL(gate, norm) -> [RESHAPE] -> MUL_MAT`) that
  `llm_graph_bf16_first` produces, skips the UNARY/norm/MUL nodes and launches
  `unary_gated_q8_1_norm_bf16_kernel`.  The kernel computes the F32 GDN-output norm (`scale * x * w`), rounds
  `op(z)` to BF16, multiplies and rounds the product to BF16, then writes the Q8_1 rows (the same warp/block layout as
  the F32 norm-gate kernel).  `ggml_cuda_should_fuse_mul_q8_1` now accepts the BF16/F32 mixed MUL pattern the norm
  gate uses (the same-type F32 path is unchanged).  The upstream GDN finisher (`gdn_ng_arm`) remains F32-only, so the
  fused gate kernel runs in its place.

Measured on gfx1201 (1x R9700, `-ngl 99`, Qwen4-35B-A3B Q4_K_M `llama-bench -p 512 -n 32 -r 2 -at f32,bf16`):

| arm | pp512 t/s | tg32 t/s |
|---|---:|---:|
| F32 default | 3914.40 ± 57.66 | 96.61 ± 1.65 |
| BF16 before this unit (`5a354f4a3` build) | 3097.6 ± 2.8 | 77.59 ± 2.87 |
| BF16 after this unit (`337738db3`) | 3105.65 ± 46.57 | **90.87 ± 0.06** |

BF16 tg32 is +17.1 % over the unit-start value and ~6 % below F32; prefill is ~79 % of F32 (unchanged by these
decode-band fusions).  Kernel profile (`rocprofv3 --kernel-trace`, Qwen4 Q4_K_M, 5-token prompt + 8 generated tokens,
same flags as §3): BF16 total **15,774 launches / 194.3 ms** vs **18,324 / 193.6 ms** before this unit (F32 reference
12,277 / 194.0 ms).  Fired counts: `rms_norm_scale_pair_typed<256,bf16>` 360, `unary_gated_q8_1_norm_bf16_kernel` 300,
`mul_mat_vec_f<bf16,...,gate_beta=true>` 210 (the remaining gate/beta evaluation width takes the prefill path),
`quantize_q8_1<bf16>` 1065 -> 765, `unary_op_kernel_strided<sigmoid,bf16>` 480 -> 320, `k_bin_bcast<mul,bf16,float,bf16>`
480 -> 180.  Remaining BF16 surpluses: `quantize_q8_1<bf16>` 765, `cpy_scalar_contiguous<bf16,float>` 600 (F32 router
weight casts), `mul_mat_vec_q_ksplit` 587+283+280+202+140+81..., `mul_mat_q` 518, `quantize_mmq_q8_1<bf16>` 514,
`k_bin_bcast<add,bf16>` 468, `hc_mix_combine_rms_gamma<bf16>` 468, and the attention output gate
(`unary_op_kernel_strided<sigmoid,bf16>` + mixed MUL + wo quantize).

Correctness / census checks (all on gfx1201, no GPU faults):
* BF16 Qwen4 Q4_K_M seed-42 greedy text: short prompt (`The capital of France is`, n=16, no `-lv`) =
  `86 chars sha=c5df6febf0a7` (unchanged from the pre-unit baseline); long prompt (`The quick brown fox jumps over
  the lazy dog`, n=12) = `64 chars sha=8410e4da2a58`, and identical with `GGML_CUDA_FUSE_GDN_NORM_GATE=0` (norm-gate
  bit-identity) and with a BF16-only gate-beta switch (both fusions reproduce the unfused chain bits).
* Default F32 coherence Qwen3.5-4B Q8_0 n24 seed 42 (`-sm layer`, 1 GPU): `111 chars sha=7e6229b260f6`, unchanged.

Next decode-band targets: the qwen4exp attention output gate (mixed BF16/F32 `sigmoid -> mul -> Q8_1` fusion), the
remaining `quantize_q8_1`/`quantize_mmq_q8_1` producer gaps, and the 600 BF16->F32 casts for F32 router weights
(MMVF F32 weight + BF16 src1 direct, with a backend capability gate).  Prefill still needs the dense MMB exact BF16
in/out and MMQ dense GLU/pair fusions.


---

## 9. Session checkpoint 2026-12-28, fourth unit (campaign branch `bf16-act-perf` commit `1144b89ab`)

Base remains `dc4e2bfc4`; backup patch
`wip/bf16-activation-perf/patches/0004-bf16-act-perf-BF16-mixed-attention-gate-MUL-Q8_1-fus.patch` restores it on top
of 0001-0003 (tree `df31869e579ef1a8c0beaae855c949fa9221f920`).

Landed:
* **BF16 mixed attention-output gate MUL -> Q8_1** (`ggml-cuda-try-fuse.cu`, `unary.cu`):
  `ggml_cuda_attn_gate_bf16_try_fuse` at the BF16 MUL (`mul->type == BF16`, one UNARY BF16 operand + one contiguous F32
  operand of the same shape, feeding RESHAPE + quantized MMVQ matmul), launching `unary_mul_bf16_f32_q8_1_kernel` to
  round `bf16(op(z)) * f32` to BF16 and write the matmul's Q8_1 rows; skips the MUL + RESHAPE.  Gated by the existing
  `GGML_CUDA_FUSE_CONT_GATE_Q8_1` switch.
* Important trap found: the gate view is a view of `Qcur_full`, and the graph allocator reuses `Qcur_full`'s buffer
  for the attention output before the MUL; a fusion that skips the gate UNARY and recomputes sigmoid from the view at
  the MUL node reads overwritten memory (greedy text diverges).  The UNARY must run, and the fused kernel reads the
  already-computed BF16 `gate_sigmoid` tensor.

Measured gfx1201 (1x R9700, Qwen4 Q4_K_M `llama-bench -p 512 -n 32 -r 2 -at f32,bf16`):

| arm | pp512 t/s | tg32 t/s |
|---|---:|---:|
| F32 default | 3832.92 ± 78.00 | 96.76 ± 1.89 |
| BF16 after unit 3 (`337738db3`) | 3105.65 ± 46.57 | 90.87 ± 0.06 |
| BF16 after attention-gate MUL fusion (`1144b89ab`) | 3092.24 ± 23.36 | 91.30 ± 0.65 |

Checks: BF16 Qwen4 Q4_K_M greedy text is unchanged both short (`The capital of France is`, n=16:
`86 chars sha=c5df6febf0a7`) and long (`The quick brown fox jumps over the lazy dog`, n=12:
`64 chars sha=8410e4da2a58`), identical with `GGML_CUDA_FUSE_CONT_GATE_Q8_1=0` on both prompts.  F32 default
coherence remains `111 chars sha=7e6229b260f6`.

---

## 10. Session checkpoint 2026-12-28, fifth unit (campaign branch `bf16-act-perf` commit `0ae8d9dbd`)

Base remains `dc4e2bfc4`; backup patch
`wip/bf16-activation-perf/patches/0005-bf16-act-perf-BF16-F32-weight-MMVF-router-topk-MoE-w.patch` restores it on top
of 0001-0004 (tree `dfd361f19170acfa7847f994e15671da6871fd49`, verified by applying 0001-0005 to a clean `dc4e2bfc4`).
Delivery `patches/`, `release.json` and block structure untouched.

Landed:
* **Dense F32 weight + BF16 src1 direct** (`src/llama-graph.cpp`, `mmvf.cu`/`mmvf.cuh`):
  `llm_graph_f32_input_act()` drops the F32 input cast for a dense F32 weight whose buffer is on a CUDA/HIP device
  (host/non-CUDA weights keep the cast; the result type stays F32 through `llm_graph_f32_act`).  `mul_mat_vec_f` gained
  the `T=float, T_y=bf16` dot and `ggml_cuda_should_use_mmvf` admits it.  Removes the ~600
  `cpy_scalar_contiguous<bf16,float>` router/shared-gate casts with bit-identical arithmetic (BF16->F32 widening is
  lossless); prefill still routes F32 weights through cuBLAS, which converts BF16->F32 internally.
* **BF16 router + topk fusion** (`topk-moe*.{cu,cuh}`, `topk-moe-dev.cuh`, `topk-moe-body.inc`, `mmvq.cu`):
  `ggml_cuda_mmvf_dot` is templated on `T_y`; `topk_moe_cuda<router>` and `mul_mat_vec_q_ksplit_router_topk` accept
  F32 or BF16 `y` (with F32 or BF16 router weights) and dispatch on the `y` type.  `ggml_cuda_router_topk_moe_ok`
  admits BF16 `y` for those weights.  Restores the router+topk fusion that the BF16-router-y change had knocked out.
* **BF16 MoE weighted reduction** (`ggml-moe-weighted-reduction.h`, `moe-weighted-reduction.cu`, `mmvq.cu`): the
  matcher accepts BF16 experts/weighted/views/adds (single MUL, F32 weights) and `ggml_cuda_op_moe_weighted_reduction`
  adds `moe_weighted_reduction_bf16_chain_v4`.  It rounds each expert product to BF16 then either sums in F32 with one
  final BF16 store (matching the default graph's `fused_add` chain) or rounds every ADD under
  `GGML_CUDA_DISABLE_FUSED_ADDMUL=1` (the fully unfused chain).  `ggml_cuda_moe_down_fold_try_fuse` now leaves the MUL
  node for this fusion when a BF16 reduction chain follows: the old BF16 MUL-only fold combined the down matmul and
  the weight with one rounding and was **not** bit-identical to the unfused chain (`GGML_CUDA_MWR_BF16_DECLINE=0`
  restores it for A/B; default 1).
* **BF16 shared-expert gate fold into HC combine+mix** (`hc-mix.{cu,cuh}`, `mmvf.cu`): `hc_shg_sig` takes the gate
  input type (`T_y` F32/BF16) and the combine kernels (`hc_mix_combine_rms_gamma[_q8]`, both `KN>0` and generic) now
  serve the BF16 SHG chain with the chain's per-op BF16 roundings.  `ggml_cuda_shexp_gate_sigmoid_try_fuse` accepts the
  BF16 sigmoid->mul->add chain and folds it; both the BF16-weight and Q8_0 HC mixers launch `<SHG=true, T=bf16>`.
  Removes the separate `sigmoid_mul_add_bf16` and shared-gate MMVF launches.
* **Q8 HC L2 prefetch parity for BF16** (`hc-mix.cu`): the BF16 Q8 HC path was missing the F32 path's `pfc`/`pfc_x`
  (w_down prefetch in the combine launch) and `ex_pf_blocks` (w_up prefetch in the down-dots launch) blocks.  Restoring
  them fixed the apparent `hc_mix_up_collapse_q8_exact` "register pressure" slowdown -- the BF16 kernel launched 260
  blocks where the F32 kernel launched 804 (3.17 -> 1.40 ms; `combine_rms_gamma_q8` 1.06 -> 2.68 ms with the shared-gate
  work, matching F32).
* Logged/remaining: the BF16 weighted-reduction kernel is ~1% slower on decode than the old (non-bit-identical) MUL
  fold + `fused_add` pair; making the down-fold epilogue round the down result to BF16 before applying the weight, or
  tuning the reduction kernel's grid, can recover it.  The prefill gap remains (~81.5 % of F32) and is the next main
  target.

Measured gfx1201 (1x R9700, Qwen4-35B-A3B Q4_K_M, `llama-bench -p 512 -n 32 -r 2 -at f32,bf16`):

| arm | pp512 t/s | tg32 t/s |
|---|---:|---:|
| F32 default (this session) | 3956.24 ± 4.27 | 96.56 ± 1.37 |
| BF16 after unit 4 (`1144b89ab`) | 3092.24 ± 23.36 | 91.30 ± 0.65 |
| BF16 after F32-weight BF16-src1 (intermediate) | 3120.29 ± 27.19 | 93.12 ± 0.68 |
| BF16 after this unit (`0ae8d9dbd`) | **3222.63 ± 18.39** | **95.34 ± 2.25** |

Correctness / census checks (gfx1201):
* BF16 Qwen4 Q4_K_M long prompt (`The quick brown fox jumps over the lazy dog`, n=12, temp 0, seed 42, no `-lv`):
  default `64 chars sha=09983a97bde5`, identical with `GGML_CUDA_ROUTER_TOPK=0`, `GGML_CUDA_FUSE_HC_SHEXP_GATE=0` and
  `GGML_CUDA_DISABLE_MWR=1`; with `GGML_CUDA_DISABLE_FUSED_ADDMUL=1` (both MWR on and off) the fully unfused per-add
  chain reads `64 chars sha=8410e4da2a58`.  Short prompt (`The capital of France is`, n=16): `88 chars
  sha=21760620d4ab` (same text as F32).
* **Greedy-baseline change explained:** the unit-4 BF16 baseline was short `86 chars c5df6febf0a7` / long `64 chars
  8410e4da2a58`.  That path included the old BF16 MUL-only down fold (a single rounding for the down+weight multiply),
  which was not bit-identical to the unfused BF16 chain.  This unit's BF16 MWR reproduces the chain (with the graph's
  default `fused_add`, or the unfused per-add chain when that fusion is off), so the BF16 baseline moves to the
  chain-exact `21760620d4ab` / `09983a97bde5` (and `8410e4da2a58` when `GGML_CUDA_DISABLE_FUSED_ADDMUL=1`).  The
  change is a correction, not a numeric regression; F32 is untouched.
* F32 default coherence Qwen3.5-4B Q8_0 n24 seed 42: `111 chars sha=7e6229b260f6` on 1 GPU (`-sm layer`) and 3 GPUs
  (`0,1,2 -sm tensor`).
* `GGML_CUDA_HC_SHEXP_LOG=1`: `hc_shexp_fold: l_last-1 q8_0 tokens 2 K 2048` and
  `hc_shexp_fold: l_last-39 bf16 tokens 1 K 2048` (the SHG fold fires on both HC weight classes under BF16).
* Short-prompt kernel profile (`rocprofv3`, 5-token prompt + 8 generated, same flags as §3): BF16 **14,446 launches /
  192.0 ms** (this session's unit-4 profile was 15,674 / 192.7 ms; F32 this build 12,277 / 185.5 ms).  Key per-kernel
  fixes: `hc_mix_up_collapse_q8_exact<1,true,false,8,bf16>` 3.17 -> **1.40 ms** (F32 1.34 ms);
  `hc_mix_combine_rms_gamma_q8<true,2,bf16>` **2.68 ms** (F32 2.80 ms); `hc_mix_down_dots_exact` **5.91 ms** (F32
  6.09 ms); `sigmoid_mul_add_bf16` gone; `mul_mat_vec_f` 1,416 -> 646 launches; `topk_moe_cuda<router>` restored.
* GPU fault check: clean (`scripts/check-gpu-faults.sh`).  New A/B diagnostic switch: `GGML_CUDA_MWR_BF16_DECLINE`
  (default 1; set 0 to restore the pre-unit BF16 MUL-only down fold); existing switches used in the matrix:
  `GGML_CUDA_DISABLE_MWR`, `GGML_CUDA_DISABLE_FUSED_ADDMUL`, `GGML_CUDA_ROUTER_TOPK`, `GGML_CUDA_FUSE_HC_SHEXP_GATE`.


---

## 11. Session checkpoint 2026-12-28, sixth unit (campaign branch `bf16-act-perf` commit `c1668145c`)

Base remains `dc4e2bfc4`; backup patch
`wip/bf16-activation-perf/patches/0006-bf16-act-perf-chain-exact-BF16-MoE-down-reduction-fo.patch` restores it on
top of 0001-0005.  Delivery `patches/`, `release.json` and block structure untouched.

Landed:
* Extended the F32-only MoE down+weighted-reduction `red_dst` fold (`ggml_cuda_mwr_fold_mark` in
  `moe-weighted-reduction.cu`, `mul_mat_vec_q_moe_red_dst_step` in `mmvq-moe.cu`, new `red_dst_type` /
  `red_bf16_add_fused` fusion args in `mm.cuh`/`common-context.cuh`) to a BF16 activation stream.  It replays the
  chain's BF16 roundings: the down result was already rounded to BF16 by the `MUL_MAT_ID` store, each expert product
  `bf16(x * w)` is rounded, then the ADD chain sums in F32 with one final BF16 store (or rounds every add under
  `GGML_CUDA_DISABLE_FUSED_ADDMUL=1`).  Single-token decode no longer launches the standalone
  `moe_weighted_reduction_bf16_chain_v4` kernel.
* The `x_scale_channel_dst` MUL-fold epilogue (`mmvq-moe.cu`, `mmvq.cu`, `mmvq-ksplit-body.inc`) rounds the down
  result to BF16 before applying the router weight when the destination is BF16, so the fast MUL fold is
  chain-exact too.  `GGML_CUDA_MWR_BF16_DECLINE` now defaults off (`=1` stands down for the standalone MWR chain
  kernel for A/B); `GGML_CUDA_MWR_FOLD=0` disables the full fold; `GGML_CUDA_DISABLE_MWR=1` still turns the MWR
  fusion off.

Checks: BF16 Qwen4 Q4_K_M long prompt (`The quick brown fox jumps over the lazy dog`, n=12) `64 chars
sha=09983a97bde5` default, with `GGML_CUDA_MWR_BF16_DECLINE=1`, with `GGML_CUDA_DISABLE_MWR=1`; with
`GGML_CUDA_DISABLE_FUSED_ADDMUL=1` `64 chars sha=8410e4da2a58` (all chain-exact).  Short prompt (`The capital of
France is`, n=16) `88 chars sha=21760620d4ab`.  F32 default coherence Qwen3.5-4B Q8_0 n24 seed 42 remains
`111 chars sha=7e6229b260f6` on 1 GPU (`-sm layer`) and 3 GPUs (`0,1,2 -sm tensor`).

Decode A/B on the same build (`llama-bench -p 512 -n 32 -r 2`, Qwen4 Q4_K_M, two interleaved rounds): BF16 tg32
avg 96.20 default (embedded full fold) vs 94.48 standalone MWR (`GGML_CUDA_MWR_FOLD=0 GGML_CUDA_MWR_BF16_DECLINE=1`)
vs 94.83 chain-exact MUL fold (`GGML_CUDA_MWR_FOLD=0`); F32 96.73.  The full fold closes the unit-5 decode gap to
~0.6 % below F32.

---

## 12. Session checkpoint 2026-12-28, seventh unit (campaign branch `bf16-act-perf` commit `a9dae9c3d`)

Backup patch `patches/0007-bf16-act-perf-BF16-qkv-chunked-GDN-prefill-on-RDNA4.patch`.

Landed:
* `gated_delta_net.cu`: the chunked-prefill dispatch now compiles for `T = nv_bfloat16` too; on RDNA4 it calls the
  BF16 chunked op, while other archs still return false and keep the sequential/MMA BF16 path.  The replay/sequential
  tail pointers were typed `const T *` so the BF16 tail uses the BF16 kernel.
* `gated_delta_net_chunked_bf16.cu`: `ggml_cuda_op_gated_delta_net_chunked_bf16` accepts a BF16-qkv graph by
  widening exact BF16 q/k/v rows into a compact F32 scratch (`gdn_cvt_bf16_f32_kernel`, 3 launches) and using the
  existing chunked KKT/scan kernels.  Widening is exact and the kernels' internal BF16 staging round is then a
  no-op on those values.  `GGML_CUDA_GDN_CHUNKED_BF16=0` restores the previous sequential BF16 behaviour.

Checks / measurements (gfx1201, Qwen4 Q4_K_M): BF16 greedy hashes `09983a97bde5` / `21760620d4ab` unchanged;
30-token prompt (`Explain in detail...`, n=16) `109 chars sha=5102c73b93a6` identical with
`GGML_CUDA_GDN_CHUNKED_BF16=0`.  `-lv 4` log shows `chunked GDN prefill n=30 K=1 n_seqs=1 (chunked 14 + sequential
tail 16)`.  Prefill profile (`llama-bench -p 512 -n 0 -r 1 -at bf16`): BF16 total 292.56 -> **271.56 ms**;
`gated_delta_net_cuda<bf16>` 25.22 -> 0.96 ms (60), new `gdn_bf16_kkt_cuda` 1.10 + `gdn_bf16_scan_cuda` 3.48 +
`gdn_cvt_bf16_f32_kernel` 3.54 ms.  `llama-bench -p 512 -n 0 -r 2 -at bf16` interleaved: 3374 vs 3232 t/s
(`GGML_CUDA_GDN_CHUNKED_BF16=0`) = **+4.4 % prefill**; F32 ~3980.

---

## 13. Session checkpoint 2026-12-28, eighth unit (campaign branch `bf16-act-perf` commit `e65bb29e9`)

Backup patch `patches/0008-bf16-act-perf-BF16-stream-HC-combine-norm-prefill-fu.patch`.

Landed:
* `hyperconn.cuh`: `ggml_cuda_hc_combine_norm_args::stream_bf16`.
* `hyperconn.cu`: new `hc_combine_norm_bf16` kernel (block per stream+token, 1024 threads) replaying the unfused
  BF16 chain: `sig = bf16(sigmoid(inject))`, `w = bf16(s2*bf16(sig)+b2)`, `mul = bf16(block_out*w)`,
  `out_res = bf16(residual+mul)`, and `out_xn = bf16(rsqrt(sum(out_res^2)/n+eps)*out_res*gamma)` with F32 gamma and
  the runtime `rms_norm_fused` one-rounding form using the same 1024-thread strided scalar reduction tree as
  `rms_norm_f32<bf16,1024,1,false>`.  The repeat-anchored `hc_combine_norm_try_fuse` matcher accepts BF16 streams
  (same window/types generalized to `st = F32|BF16`, gamma stays F32; BF16 does not take the single-block alias arm
  and skips the legacy BLK16/RES16 flag setup).  Replaces the prefill `k_bin_bcast` repeat+mul+add and
  `rms_norm_f32<bf16>` launches; `GGML_CUDA_DISABLE_HC_FUSION=1` disables it.

Checks: 30-token BF16 prompt greedy hash `109 chars sha=5102c73b93a6` identical with and without
`GGML_CUDA_DISABLE_HC_FUSION=1`; short/long hashes `21760620d4ab` / `09983a97bde5` unchanged; F32 coherence
`7e6229b260f6` unchanged on 1 GPU and 3 GPUs.

Measured gfx1201 (1x R9700, Qwen4-35B-A3B Q4_K_M, `llama-bench -p 512 -n 32 -r 2 -at f32,bf16`):

| arm | pp512 t/s | tg32 t/s |
|---|---:|---:|
| F32 default (this session) | 4028.89 ± 58.34 | 97.21 ± 1.22 |
| BF16 after unit 5 (`0ae8d9dbd`) | 3222.63 ± 18.39 | 95.34 ± 2.25 |
| BF16 after unit 6/7 (before HC combine-norm BF16; GDN A/B) | ~3374 | 96.20 (full fold A/B) |
| BF16 after units 6-8 (`e65bb29e9`) | **3625.60 ± 1.94** | **96.48 ± 2.28** |

Prefill A/B on the same build (`-p 512 -n 0 -r 2 -at bf16`, two rounds): default 3641 t/s vs
`GGML_CUDA_DISABLE_HC_FUSION=1` 3409 t/s (**+6.1-6.8 % prefill**).  Remaining prefill gap (~90 % of F32): routed
k-quant MoE gate/up+down still falls back from the exact INT8-WMMA `mkqk`/`mkqi` kernels to stock MMQ under BF16
(~25 ms in the prefill profile), F32/BF16-weight HC MMB GEMMs decline on BF16 activation (~15 ms), and the GDN
BF16 scratch conversion (`gdn_cvt_bf16_f32_kernel` 3.54 ms) can be removed by templating the chunked kernels'
q/k/v loads.  Decode is ~0.6-0.8 % behind F32.

---

## 14. Session checkpoint 2026-12-28, ninth unit (campaign branch `bf16-act-perf` commit `79f6f5e49`)

Backup patch `patches/0009-bf16-act-perf-exact-INT8-WMMA-routed-MoE-on-BF16-act.patch`.

Landed:
* `mmq-moe-kq-f16.cu`: the exact INT8-WMMA k-quant routed-expert path (`mkqk_*`, Q4_K/Q5_K/Q6_K) now serves
  BF16 activation (`src1`) and BF16 result streams.  The activation quantizer (`mkqk_quantize_q8_1_kernel` /
  `_flat_kernel`) templates on `src_t` with the exact `quantize_load4` BF16->F32 widening (same Q8_1 values as
  stock `quantize_mmq_q8_1`), and the kernels take a runtime destination type.  `mkqk_kernel` stores BF16
  directly; `mkqk_glu_kernel` replays the unfused BF16 chain's roundings: gate and up accumulators rounded to
  BF16 before SwiGLU, output rounded once more on store.  The fused-GLU and dst type predicates accept BF16, and
  the IQ/Q5_0/Q8_0 exact kernels plus the opt-in f16 arms stay F32-only (a BF16 stream declines to stock MMQ).
* `mmq.cuh`: the stock `has_gate` MMQ gate+up+GLU epilogue now also rounds gate and up to BF16 before the GLU when
  `type_dst == BF16`, so the stock path and the exact mkqk path agree with the unfused chain; F32 is untouched.
* `mmq.cu`: the early routed-expert mkqk dispatch now accepts a BF16 destination for the single-node down
  projection, and a new BF16 routed gate+up+GLU call feeds `{fusion->gate, src0}` + `glu_dst = dst` into the
  exact fused kernel (only when `glu_op == SWIGLU`, RDNA4, exact GLU enabled).

Census (`GGML_CUDA_MOE_KQ_CENSUS=1`, `-lv 4`, 30-token prompt, Qwen4 Q4_K_M BF16):
`MOE_KQ_CENSUS dev=0 int8=0 mmq_j=0 mmq_q4=0 mmq_in_place=0 mmq_other=0 f16=78 f16_declined=0 f16_glu=39`
(39 fused gate+up+GLU + 39 down launches).

Checks / measurements (gfx1201, Qwen4 Q4_K_M):
* BF16 greedy hashes: short 5-token prompt 88 chars `sha=21760620d4ab` unchanged; long 9-token prompt 64 chars
  `sha=8410e4da2a58` and 30-token prompt 105 chars `sha=e0029f8efdf1`, both identical across
  `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1`, `GGML_CUDA_DISABLE_MOE_MMQ_FUSION=1`, both together, and
  `GGML_CUDA_DISABLE_FUSED_ADDMUL=1` (chain-exact).  The multi-token prompt hashes changed from the pre-unit
  values because the old stock `has_gate` BF16 fusion rounded only once; the decode-band short prompt is
  unchanged.
* F32 coherence Qwen3.5-4B Q8_0 n24 seed 42 remains `111 chars sha=7e6229b260f6` on 1 GPU (`-sm layer`) and
  3 GPUs (`0,1,2 -sm tensor`).  GPU fault check clean.
* Prefill profile (`llama-bench -p 512 -n 0 -r 1 -at bf16`): BF16 total kernel time 249.05 -> **228.95 ms**
  (F32 profile 224.44 ms).  `mkqk_glu_kernel<0,32>` 45.67 ms / 78 + `mkqk_kernel<0,32>` 24.19 ms / 78 replace
  stock `mul_mat_q<Q4_K,16,has_gate>` 61.53 ms + `mul_mat_q_routed_compact<Q4_K>` 28.32 ms; `mkqk_glu` is
  45.67 ms vs F32 44.76 ms, `mkqk` 24.19 vs F32 24.87 ms.
* BF16 prefill A/B (same build, `llama-bench -p 512 -n 0 -r 1 -at bf16`, two interleaved rounds):
  default 3954.46 / 3960.14 t/s vs `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` 3634.75 / 3624.85 t/s = **+9.0 %**.
* Combined `llama-bench -p 512 -n 32 -r 2 -at f32,bf16`: F32 pp512 4069.50 ± 55.76 / tg32 96.16 ± 1.93 t/s;
  BF16 pp512 3887.46 ± 191.98 / tg32 96.29 ± 1.50 t/s (box jitter high; standalone `-p 512 -n 0 -r 2 -at bf16`
  read 3972.20 ± 15.78 t/s, ~98 % of F32 prefill and decode parity).

Remaining prefill gap (~2 % of F32 in the profile): F32/BF16-weight HC MMB GEMMs decline on BF16 activation and
fall to cuBLAS (~20 ms vs ~10 ms on F32; `mmb_supported_mm` rejects `bf16_io && !quant`), the GDN BF16 scratch
conversion (`gdn_cvt_bf16_f32_kernel` 3.56 ms), and `dsv4_hc_pre<bf16>` 6.27 ms vs F32 3.69 ms.

---

## 15. Session checkpoint 2026-12-28, tenth unit (campaign branch `bf16-act-perf` commit `17febca51`)

Backup patch `patches/0010-bf16-act-perf-F32-weight-MMB-tiny-M-f32-split-on-BF1.patch`.

Landed:
* `mmb.cu`: `ggml_cuda_mmb_supported_mm` admits a BF16 `src1` with an F32 result for the F32-weight paths
  (`src0->type == F32 && src1->type == BF16 && dst->type == F32`) when the shape is one the `mmb_tiny_m_f32`
  or `mmb_f32split` predicates claim, with an 8-byte BF16 pointer-alignment check.  `mmb_f32split_kernel`
  takes `const void * X` and a runtime `x_bf16` flag; its B-tile load widens four BF16 values exactly to
  float before the existing F16 hi/lo split.  The F32 tiny-M branch passes the graph's BF16 tensor directly
  through the kernel's existing `XBF16` template path.  Other F32/BF16-weight paths keep their F32-only
  predicates (wrapper converts).

MMB census/log (`GGML_CUDA_MMB_LOG=1`, BF16 `-p 512 -n 0`): `ffn_gate_inp` (M=256 K=2048 T=512) and
`ffn_gate_inp_shexp` (M=1 K=2048 T=512) now show `MMB_DENSE` and run `mmb_f32split` and
`mmb_tiny_m_f32<4,1,true,false>`.

Checks / measurements (gfx1201, Qwen4 Q4_K_M):
* BF16 greedy hashes unchanged: short 5-token prompt 88 chars `sha=21760620d4ab`; long 9-token prompt 64 chars
  `sha=8410e4da2a58`; 30-token prompt 105 chars `sha=e0029f8efdf1`.
* F32 coherence Qwen3.5-4B Q8_0 n24 seed 42 remains `111 chars sha=7e6229b260f6` on 1 GPU (`-sm layer`) and
  3 GPUs (`0,1,2 -sm tensor`).  GPU fault check clean.
* Prefill profile (`llama-bench -p 512 -n 0 -r 1 -at bf16`): BF16 total kernel time 228.95 -> **223.19 ms**
  (F32 224.44 ms).  `mmb_f32split_kernel<64,32,16,16,false>` 5.63 ms/78 replaces cuBLAS
  `MT64x64x16` 11.31 ms/78; `mmb_tiny_m_f32_kernel<4,1,true,false>` 0.86 ms/78 replaces the F32 shared-gate
  path (F32 `mmb_tiny_m_f32_kernel<4,1,false,false>` 1.93 ms).
* Same-build BF16 prefill A/B (`llama-bench -p 512 -n 0 -r 1 -at bf16`, two interleaved rounds): default
  4053.83 / 3994.58 t/s vs `GGML_CUDA_MMB_F32SPLIT=0 GGML_CUDA_MMB_TINY_M=0` 3957.93 / 3979.63 t/s = avg
  **+1.4 %** (box jitter high on single runs; profile delta is ~2.5 %).
* Combined `llama-bench -p 512 -n 32 -r 2 -at f32,bf16`: F32 pp512 4128.06 ± 25.29 / tg32 96.64 ± 1.40 t/s;
  BF16 pp512 4081.75 ± 78.76 / tg32 96.44 ± 1.55 t/s.  `-p 512 -n 0 -r 2 -at f32,bf16`: F32 4130.97 ± 7.29,
  BF16 4043.16 ± 0.85 t/s (~98 % of F32 prefill; BF16 profile kernel total is now 1.25 ms below F32).

Remaining items: the GDN BF16 scratch conversion (`gdn_cvt_bf16_f32_kernel` 3.56 ms), the BF16 `hc_gate_mix`
decline (extra `dsv4_hc_pre` + stock Q8_0 MMQ gate), `dsv4_hc_pre<bf16>` 6.27 ms vs F32 3.69 ms, and then the
campaign gates (default F32 prefill-logit 0.000000, BF16 KLD/test-backend-ops/MTP/server, cross-arch).

---

## 16. Session checkpoint 2026-12-28, eleventh unit (campaign branch `bf16-act-perf` commit `5738cc49a`)

Backup patch `patches/0011-bf16-act-perf-read-BF16-GDN-q-k-v-directly-in-the-ch.patch`.

Landed:
* `gated_delta_net_chunked_bf16.cu`: the RDNA4 chunked KKT (`gdn_bf16_kkt_cuda`) and scan
  (`gdn_bf16_scan_cuda`) kernels take `const void *` q/k/v plus a BF16 flag, and load BF16 q/k/v directly
  instead of going through `gdn_cvt_bf16_f32_kernel` and an F32 scratch.  KKT stage/non-stage paths use the
  native bf16 fragment loaders (`uint2` / `gdn_fragGo`); the scan prefetch loads `uint4` directly and the q
  fragment uses `gdn_fragGo`.  Element strides come from the BF16 tensor's `nb[1..3] / 2`.  A 16-byte
  data-alignment and 8-element stride check keeps the old conversion path as a fallback;
  `GGML_CUDA_GDN_CHUNKED_BF16_CVT=1` forces it for A/B.

Checks / measurements (gfx1201, Qwen4 Q4_K_M):
* BF16 greedy hashes unchanged: short 88 chars `21760620d4ab`; long 64 chars `8410e4da2a58`; 30-token 105 chars
  `e0029f8efdf1` identical with `GGML_CUDA_GDN_CHUNKED_BF16_CVT=1`; a ~100-token multi-chunk prompt 68 chars
  `cd26420a68b2` identical with and without the switch.
* F32 coherence Qwen3.5-4B Q8_0 n24 seed 42 remains `111 chars sha=7e6229b260f6` on 1 GPU (`-sm layer`).
  GPU fault check clean.
* Prefill profile (`llama-bench -p 512 -n 0 -r 1 -at bf16`): BF16 total kernel time 223.19 -> **216.42 ms**
  (F32 224.44 ms).  `gdn_cvt_bf16_f32_kernel` gone; `gdn_bf16_scan_cuda<64>` 3.32 ms/60, `gdn_bf16_kkt_cuda<2,true>`
  0.76 ms/60, `gated_delta_net_cuda<bf16>` 0.93 ms/60.
* Same-build BF16 A/B (`llama-bench -p 512 -n 0 -r 1 -at bf16`, two interleaved rounds): default 4082.61 /
  4116.93 t/s vs `GGML_CUDA_GDN_CHUNKED_BF16_CVT=1` 4053.23 / 4043.54 t/s = avg **+1.3 %**.

Remaining optional item: BF16 `hc_gate_mix` decline (extra `dsv4_hc_pre` ~2.6 ms and stock Q8_0 MMQ gate),
then the campaign gates.

---

## 17. Session checkpoint 2026-12-28, twelfth unit (campaign branch `bf16-act-perf` commit `150312776`)

Backup patch `patches/0012-bf16-act-perf-chain-exact-BF16-hc_gate_mix-fusion.patch`; the series 0001-0012
applies strictly to `dc4e2bfc4` with tree `2922ee438e4b1518f5a35789ad1f150288fc6994` (verified by `git am` in a
temporary worktree).  Delivery `patches/`, `release.json` and block structure untouched.

Landed:
* `hyperconn.cu` `ggml_cuda_hc_gate_mix_try_fuse`: path (b) (`MUL_MAT -> RESHAPE(view) -> GGML_OP_DSV4_HC_PRE`)
  now accepts a BF16 `pre` as well as F32, requiring the gate node, `lo`, `pre` and `pre->src[0]` to share the
  type.  Path (a) (the closed unfused chain matcher) is F32-only (its matcher requires F32 tensors), so it is
  unchanged.
* `mmb.cu`:
  - `mmb_q80_quant_act_bf16_kernel`: BF16-source form of the exact MMQ D4 per-32 quantizer; each BF16 value is
    widened exactly to F32 (same as `quantize_load4`), then the identical per-32 rule/scale layout as stock
    `quantize_mmq_q8_1` for a BF16 `src1` (80 launches on Qwen4 prefill, 0.24 ms).  Requires an 8-byte aligned
    `lo` pointer.
  - `hc_gate_mix_i8_kernel<HC, WTYPE, XN_BF16>`: new `XN_BF16` template branch reads BF16 `xn` directly, rounds
    the gate accumulator to BF16 before sigmoid (`mmb_f2bf`), replays `dsv4_hc_pre<bf16>`'s non-FMA per-stream
    `gm_mul_rn`/`gm_add_rn` chain and the `scale` multiply, and writes the BF16 destination.  The F32 branch is
    textually unchanged.
  - `ggml_cuda_hc_gate_mix`: admits the BF16 stream only on the exact IQ4_NL/Q8_0 INT8-WMMA path on RDNA3/4
    (`lo`/`xn`/`dst` all BF16, `wtype <= 1`, `lo` 8-byte aligned, non-capturing); BF16 hc-gate weights (wtype 2)
    still decline and keep their existing fallback.  `LLAMA_HC_GATEMIX_BF16=0` disables the BF16 admission for
    A/B (default on).  Census gains `bf16_stream=`.
* `F32` behavior is unchanged (`rdna4_exact`/`rdna3_exact`/`gen_opt_in` and the non-i8 paths untouched).

Census (`-lv 4`, 600-token prompt, Qwen4 Q4_K_M BF16):
`hc_gate_mix: dev=0 mode=1 calls=40 (bf16_xn=0, bf16_stream=40, f32_xn_2d=0, f32_xn_3d=0, i8_exact=40) wtype=(iq4_nl=0, q8_0=40, bf16=0)`.
Per pass 40 `hc_attn_up` Q8_0 gates fuse (`path=i8_exact`); the 39-40 `hc_ffn_up` BF16-weight gates reject as
wtype 2 and stay on their previous cuBLAS/DSV4_HC_PRE path.

Checks (gfx1201, 1x R9700, Qwen4 Q4_K_M BF16, same flags as §16):
* Greedy text is bit-identical to the unfused BF16 chain: short prompt 88 chars `sha=21760620d4ab`; long prompt
  64 chars `sha=09983a97bde5` (and `8410e4da2a58` with `GGML_CUDA_DISABLE_FUSED_ADDMUL=1`); a 600-token
  multi-chunk prompt 51 chars `sha=54c4744ca136` — all identical across default, `LLAMA_HC_GATEMIX=0` (unfused)
  and `LLAMA_HC_GATEMIX_BF16=0`.
* F32 coherence Qwen3.5-4B Q8_0 n24 seed 42 remains `111 chars sha=7e6229b260f6` on 1 GPU (`-sm layer`) and
  3 GPUs (`0,1,2 -sm tensor`).  GPU fault check clean.

Profile (`llama-bench -p 512 -n 0 -r 1 -at bf16` under `rocprofv3 --kernel-trace`; profile run includes two
passes, total launch count 5357 -> 5277):

| family | unit 11 (`5738cc49a`) | unit 12 (`150312776`) |
|---|---:|---:|
| `dsv4_hc_pre<true,bf16,...>` | 158 / 6.582 ms | 78 / 3.123 ms |
| `mul_mat_q<Q8_0,128,false>` gate group (T=512 grid) | 100 / 7.030 ms | 20 / 3.655 ms |
| `quantize_mmq_q8_1<bf16>` gate group (grid_y=1) | 158 / 1.936 ms | 78 / 0.957 ms |
| `hc_gate_mix_i8_kernel<4,1,true>` | — | 80 / 5.693 ms |
| `mmb_q80_quant_act_bf16_kernel` | — | 80 / 0.238 ms |

Net per-family change: 7.813 ms removed vs 5.931 ms added = **-1.88 ms across the two-pass profile** (~0.94 ms
per pp512 pass; total kernel time itself is dominated by run-to-run jitter, 219.05 -> 222.67 ms).

Same-build BF16 prefill A/B (`llama-bench -p 512 -n 0 -r 2 -at bf16`, three interleaved rounds):
default `4168.38 / 4161.09 / 4156.97` t/s (avg 4162.15) vs `LLAMA_HC_GATEMIX_BF16=0`
`4127.98 / 4111.41 / 4142.10` t/s (avg 4127.16) = **avg +0.85 %**.

Remaining known prefill item: BF16-weight (`wtype 2`) HC gates on the `hc_ffn_up` side stay on their existing
cuBLAS F32-temp + `dsv4_hc_pre<bf16>` path by design (a BF16-WMMA fused path would not reproduce the unfused
BF16 chain bit-for-bit, and BF16 hc-gate weights stay opt-in `LLAMA_HC_GATEMIX=2` by policy).  Tuning checkpoint
reached; next is the Phase 2 campaign promotion gates.

---

## 18. Session checkpoint 2026-12-28, unit 13 + Phase 2 promotion gates (campaign branch `bf16-act-perf` commit `2bd12ba70`)

Backup patch `patches/0013-bf16-act-perf-gate-MUL_MAT_ID-needs_sync-on-the-dispatc.patch`; series 0001-0013
applies strictly to `dc4e2bfc4` with tree `68f5d36a941e9de31a7c35dd5c8220807ea049e1` (verified by `git am` in a
temporary worktree).  Delivery `patches/`, `release.json` and block structure untouched.

Landed (gate fix):
* `mm.cu` `ggml_cuda_mul_mat_id_needs_sync`: the few-row MMQ and MMF predicates are now gated on
  `dst->type == GGML_TYPE_F32`, exactly as `ggml_cuda_mul_mat_id()` does.  Without this, the BF16-result
  fallback test cases (e.g. `type_a=f16, type_b=f32, type_dst=bf16, n=32`) skipped both routes in the dispatch
  but `needs_sync` had already returned false, tripping the sort/scatter assert.  This was caught by the
  Phase 2 `test-backend-ops -o MUL_MAT_ID` gate (rc 134 before, clean after).

Phase 2 promotion gates run on gfx1201 (1x R9700, campaign branch build `2bd12ba70`):
* **Op matrices**: `test-backend-ops -b ROCm0 -o MUL_MAT` **4126/4126**; `-o MUL_MAT_ID` **1805/1805**.
* **Default F32 prefill logits**: canonical `scripts/gate-prefill-logits.sh` (Qwen3.8-27B-Q8_0, base
  `c0df3ced6`) **0.000000 mean KLD / 100.000 % same-top-p PASS**.
* **BF16 prefill logits**: `scripts/gate-prefill-logits.sh --candidate-env "LLAMA_ARG_ACT_TYPE=bf16"`
  **0.000866 mean KLD / 98.833 % same-top-p PASS** (limits 0.005 / 98.0; recorded r675 opt-in row 0.000783 /
  98.696).
* **F32 coherence**: Qwen3.5-4B Q8_0 n24 seed 42 remains `111 chars sha=7e6229b260f6` on 1 GPU (`-sm layer`)
  and 3 GPUs (`0,1,2 -sm tensor`).
* **BF16 greedy text** (Qwen4 Q4_K_M): short 88 chars `21760620d4ab`, long 64 chars `09983a97bde5`
  (`8410e4da2a58` with `GGML_CUDA_DISABLE_FUSED_ADDMUL=1`), 600-token multi-chunk 51 chars `54c4744ca136`;
  identical across default, `LLAMA_HC_GATEMIX=0` and `LLAMA_HC_GATEMIX_BF16=0`.
* **MTP four-axis** (Qwen4 Q4_K_M BF16 + external `mtp-Qwen4-35B-A3B-Q4_0.gguf`, `--spec-draft-n-max 7`,
  `-n 2000`, prompts `prompts/{reasoning,prose-rdna-boosts,code-python,recall}.txt`, reasoning on R / off P,C,K):
  `none` == `draft-mtp` byte-identical on all four axes, and generation >= none on all four:

  | axis | `none` text / t/s | `draft-mtp` text / t/s |
  |---|---|---|
  | R (reasoning) | 7564 chars `9f20550520db` / 118.8 | 7564 chars `9f20550520db` / 123.5 |
  | P (prose) | 2747 chars `5d7c8e4f5ae0` / 142.4 | 2747 chars `5d7c8e4f5ae0` / 147.3 |
  | C (code-python) | 8824 chars `d76b20260d9b` / 183.6 | 8824 chars `d76b20260d9b` / 189.7 |
  | K (recall) | 2164 chars `a36b056175c4` / 251.1 | 2164 chars `a36b056175c4` / 251.9 |

  Prose `-lv 4` acceptance **0.55495 (707/1274)** mean len 4.88, acc per pos
  `(0.857, 0.747, 0.654, 0.555, 0.429, 0.368, 0.275)`; both target and draft contexts log
  `resolve_act_type: act_type = bf16` (2 lines, 0 declines).
* **Server shape** (Qwen4 Q4_K_M BF16 + `mtp-Qwen4-35B-A3B-Q4_0.gguf`, `--spec-type draft-mtp
  --spec-draft-n-max 2`, ctx 8192, q8_0 KV, port 18038): two `resolve_act_type: act_type = bf16` lines,
  **0 declines**; short prompt (`The capital of France is`, n_predict 128) decode **149.16 t/s**, draft
  acceptance 0.86022, output ` Paris. The capital of Germany is Berlin...`; 4001-token prompt prompt-eval
  **4125.05 t/s**, output ` The`.  F32 control on the same server shape reads the **same output strings**,
  with 4279.10 t/s prompt eval and 168.39 t/s MTP decode (acceptance also 0.86022).  **Finding to report:**
  on this short-prompt server-MTP arm BF16 prefill is -3.6 % and MTP decode -11.4 % vs F32 despite identical
  acceptance and identical output; plain `llama-bench` decode is at parity/slightly ahead (below).  Note the
  original Qwen4 GSQ-RCO-IQ3_S model directory is not present in `/llm/models/Qwen4` on this box, so the
  server shape was run on Q4_K_M + the external MTP head.
* **llama-bench matrix**: Qwen4 Q4_K_M `-p 512 -n 32 -r 2 -at f32,bf16`: F32 pp512 **4155.87 ± 29.22**,
  tg32 **96.46 ± 1.60**; BF16 pp512 **4196.89 ± 11.77** (+1.0 %), tg32 **97.86 ± 0.86** (+1.45 %).
  Qwen3.5-4B Q8_0 `-p 512 -n 64 -r 2 -at f32,bf16`: F32 pp512 **9111.81 ± 524.47**, tg64 **107.79 ± 0.72**;
  BF16 pp512 **8489.60 ± 207.09** (93.2 % of F32), tg64 **105.31 ± 0.05** (97.7 %).
* GPU fault check clean.  Default F32 canonical KLD and BF16 candidate KLD were re-run after the `mm.cu`
  gate fix (same values).
* **Cross-arch (owed)**: the campaign series 0001-0013 applies strictly to `dc4e2bfc4` with tree
  `68f5d36a941e9de31a7c35dd5c8220807ea049e1` on both `fingon` (gfx1100/RDNA3) and `halo`
  (gfx1151/RDNA3.5), but the remote cold rebuild was still in progress at this checkpoint and was
  stopped; remote `~/llama.cpp` was restored clean to `rdna-boosts`.  Cross-arch correctness/perf
  runs remain to be done.
