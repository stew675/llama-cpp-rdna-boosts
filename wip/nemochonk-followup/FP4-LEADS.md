# FP4 and decode leads for NemoChonk (investigation notes, 2026-12-27)

> **Campaign state (continued from `archive/work/nemochonk-prefill/`, archived 2026-12-27):** `FP4-L1` (MXFP4 in
> `MOE_CPU_MISS_POOL`) was implemented and **REFUTED** for this shape (see the L1 measurement outcome section and
> `MEASUREMENTS.md` §28 in the archive): do not retry it unless the architecture changes.  `FP4-L2`..`FP4-L6` are
> still unmeasured leads, not validations.  The r667 decode promotion (blocks `0010`/`0012`) removed the dense-attention
> depth cost and the decode indexer fallback; re-profile before choosing among L2/L3.


**Status:** research notes only, with the first baseline measurements in `MEASUREMENTS.md` §27-§30 (2026-12-27:
MXFP4-pack and Q4_K_XL-pack decode baselines, the host-pool cold-map decode finding and its WIP fix in §30,
census confirming `MOE_CPU_MISS_POOL` does not arm on MXFP4, and plain/MTP decode kernel profiles). No delivery
patches touched; the host-pool decode WIP lives on `~/llama.cpp` branch `wip/nemochonk-decode-r664`
(`99b5a5cf9`), separate from the refuted FP4-L1 branch `wip/nemochonk-decode` (`78b161d82`). This file records
ideas worth trying from an external-engine investigation (Caldera's FP4 handling, including its `mistral5`
NemoChonk path), translated into delivery-tree work items and oracles.

**Rule 1 still applies:** do not copy, vendor, adapt or diff-apply another engine's source code. The
provenance pointers below are for the investigation record only; any implementation must be written
independently against the delivery tree and validated with this campaign's measurement/oracle rules.

**Why this belongs in this campaign:** the target model's routed experts are MXFP4, and the real server
configuration runs `-ncmoe 40 -lme mirror` with `draft-mtp` (`--spec-draft-n-max 3`), so both prefill and
decode/verify are dominated by MXFP4 routed-expert execution and host-expert residency. The campaign's
existing STEP 4 covers the prefill grouped MXFP4 path; the decode/verify side and the CPU host path were not
covered there.

## Model and run shape (facts)

- Model: `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/`
  - 40 trunk blocks, 28 MoE layers, 512 experts per layer, top-10, latent size 768, expert intermediate 4096,
    one shared expert; 4 dense layers; 32 GDP layers; 8 DSA/MQA layers; separate MTP Q8_0 head.
  - Routed experts are **MXFP4**: 56 tensors (`ffn_up_exps` shape `{768, 4096, 512}` in GGML order;
    `ffn_down_exps` shape `{4096, 768, 512}`), about 47.9 GB total.
  - Dense trunk is BF16/F32 (about 8-10 GB); total model about 54 GiB.
- Common server shape (`runme` in the model directory):
  - `HIP_VISIBLE_DEVICES=0`, one R9700 (`gfx1201`, 32 GiB), Ryzen 7 9800X3D (AVX-512 VNNI), 93 GiB RAM.
  - `-ncmoe 40 -lme mirror`: all routed-expert layers are host-resident (pinned mirror).
  - `--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.05`: target verify width up to 4 rows.
  - `--cache-type-k q8_0 --cache-type-v q8_0 --kv-window 65536 --ctx-size 262144 --ubatch-size 2048`.
  - `--threads 15 --cpu-range 1-15 --cpu-strict 1`.

## What the delivery already has (do not duplicate)

- **Prefill MXFP4**: RDNA4 exact grouped routed-expert path, Q8_1 activations x doubled-E2M1 INT8 WMMA,
  tail-aware tiling (`BN=128/96/64/32`), enabled at `T >= 64`:
  `ggml/src/ggml-cuda/mmb.cu:8446-8478` (`ggml_cuda_mmb_supported_mmid`, t_min 64 for RDNA4 MXFP4),
  kernel `mmb_routed_exact_gemm_kernel` and launch around `mmb.cu:6846` and `:7300`.
- **Prefill activation fusion**: relu2 + per-32 Q8_1 producer and cross-split handoff, avoiding the FP32 SQR
  materialization when it has no other reader:
  `mmb.cu:2386-2590` (`ggml_cuda_ffn_act_q8_1_try_fuse`, `mmb_ffn_act_q8_1_xsplit_impl`),
  `ggml-cuda-try-fuse.cu:2386-2590`.
- **Decode/verify routed path**: `mul_mat_vec_q_moe` (`ggml/src/ggml-cuda/mmvq-moe.cu:69-180`, launch
  `:540+`), one warp per token per expert lane; MXFP4 instantiated at `mmvq-moe.cu:854`.
  RDNA4 decode/verify band does **not** take the MMB exact grouped path because it requires `T >= 64`.
- **Decode activation fusion**: `ggml_cuda_ffn_act_q8_1_try_fuse` handles the MMVQ path for NemoChonk's
  relu2 chain and can pass `need_dst=false` when the matmul is the only reader; verify the exact `write_dst`
  behavior on the decode graph before adding another activation fusion.
- **Host-experts / expert cache**: pinned host master + VRAM slab/arena + gather/staging/remap in blocks
  `0008`/`0012`/`0015`; `-lme mirror` holds the full host set.
- **CPU-miss expert pool**: opt-in `MOE_CPU_MISS_POOL` (default off) with AVX2/scalar workers and a mapped
  doorbell, but supported types are only Q4_K, Q6_K, Q8_0, IQ3_S, IQ2_S:
  `moe-cpu-pool-plan.h:29-36`, `moe-cpu-pool.h:75-85`, `moe-cpu-pool-kernels.h:1198`, `:1272`,
  `mmvq-moe.cu:95`, `:686`, `:822`. **MXFP4 is not supported today.**
- **FP4 conversion on HIP**: `get_int_from_table_16` already uses the RDNA `v_perm` E2M1 table idiom
  (`ggml/src/ggml-cuda/quantize-unpack.cuh:45-67`), so the conversion primitive is not a new gap by itself.

## Leads, in priority order

### FP4-L1 (highest): add MXFP4 to the CPU-miss host-expert pool

**Idea.** Compute a share of host-resident MXFP4 expert misses on the CPU from pinned RAM while the GPU
computes VRAM-resident hits, removing those experts' PCIe/UVA traffic from the decode/verify critical path.
This is the clearest fit for `-ncmoe 40 -lme mirror` on this box: 48 GB of MXFP4 experts in RAM, 32 GiB card,
MTP verify width 4.  Baseline confirmed in `MEASUREMENTS.md` §27.2: `MOE_CPU_MISS_POOL=auto` logs no arm line
because `GGML_TYPE_MXFP4` is rejected by `moe_cpu_pool_qtype_from_ggml()`, and the MXFP4-pack 8K census read
62.8 % hit / 37.2 % fill with a 47.5 % resident arena.  (The apparent 28.6 % `moe_cache_gather_kernel` in the
MTP trace is short-prompt prefill, not decode; decode-only MTP is dense Q8_0 55.9 % + routed MXFP4 26.8 %.)

**External reference.** Caldera's `mistral5` host tier computes off-card experts on a CPU worker pool through
a doorbell (`src/models/mistral5/experts.cpp`), with AVX2/AVX-VNNI/AVX-512 multi-token MXFP4 row kernels
(`src/kernels/cpu/mxfp4_avx512.cpp`, `mxfp4_avx2.cpp`, `mxfp4_avx2_rows.inc`), dispatched from
`src/kernels/cpu/native_expert.cpp:505-512` and `:558-563`. The AVX-512 kernel decodes a 64-value pair of
MXFP4 blocks once into a 512-bit register and applies it to up to 8 tokens; per token it is bitwise equal to
`ggml_vec_dot_mxfp4_q8_0`. Caldera's gateless NemoChonk up matrix reuses the down-row kernel with a relu2
epilogue (`native_expert.cpp:382-397`).

**Delivery work items (blocks 0006/0008/0012/0015, details for maintainer review only):**
- Add `MOE_CPU_QTYPE_MXFP4` to `moe-cpu-pool-plan.h` (`enum` and `moe_cpu_pool_qtype_supported`), map
  `GGML_TYPE_MXFP4` in `moe-cpu-pool.h`, and thread the new type through `moe-cpu-pool.cu` and
  `moe-expert-cache.cu` qtype checks.
- Add `moe_cpu_block_mxfp4 { uint8_t e; uint8_t qs[16]; }` (17 bytes per 32 values) and
  `moe_cpu_row_bytes_for_qtype(MXFP4, ncols_x) = (ncols_x / 32) * 17`.
  NemoChonk up rows: `768 / 32 * 17 = 408 B`; down rows: `4096 / 32 * 17 = 2176 B`. Both geometries are
  multiples of 64 and fit the existing pool constraints.
- Port the multi-token row kernels into `moe-cpu-pool-kernels.h` in the pool's own style:
  - adapt the activation reader to `moe_cpu_block_q8_1` (36 B: use the first half of `ds` as the fp16 `d`,
    ignore `ds.y`, read `qs` at byte offset 4);
  - prep the Q8_1 blocks per token into the pair layout once per `kRowTile` (64 rows), not per row;
  - process 2 rows at a time and 1..8 tokens per pass (AVX-512 VNNI first on the 9800X3D, AVX2/VNNI and
    scalar fallback).
- Add the gateless up path for NemoChonk: either apply capped squared ReLU in the CPU task epilogue, or
  initially leave the existing GPU `ffn_act` node between the two delegated matmuls and measure both.
- Extend `moe_cpu_pool` job grouping so same-expert entries across tokens can share one weight decode, or
  start with one token per job (verify width 4 means up to 4 jobs per expert); measure the gain of grouping.
- `mmvq-moe.cu`: add `GGML_TYPE_MXFP4` to the `kCpuPoolType` / CPU-pool launch guards (`:95`, `:686`,
  `:822`).

**Oracle / validation.**
- First: confirm the current baseline census (run `-lv 4` with the server shape and check the
  `moe_cpu_pool:` lines; MXFP4 should be declined by `moe_cpu_pool_qtype_supported` today).
- Op-level: fixed MXFP4 rows x Q8_1 rows compare CPU kernel against GPU MMVQ/CPU ggml reference at NemoChonk
  dims (768 and 4096); record per-token bits. Caldera's kernel is bitwise to ggml CPU dot, but the GPU MMVQ
  path reduces K in a different thread order, so do not claim greedy purity without a dedicated compare.
- Model: pinned 8K text `77e8cc853f26` / production 8K `c9756d944848` (campaign anchors), 8K/32K logits and
  32K KLD gate `0.000570 / 98.968 %`, MTP plain == draft-mtp. Keep `MOE_CPU_MISS_POOL` opt-in per delivery
  policy until the oracle is proven; measure `MOE_CPU_MISS_POOL=auto`, `MOE_CPU_MISS_POOL_THREADS` (4/6/8/12)
  and `MOE_CPU_MISS_POOL_PCIE_FRAC` sweep on the real server/`llama-bench` shape.
- Census: `moe_cpu_pool: dev N armed (... qtype=...)`, `batches/jobs/weight_read/time/gbs/l2_ram`,
  `gpu_timeouts/gpu_overflows`, and the server `-lv 4` expert-cache lines.

**Risks / notes.** CPU pool arithmetic is not guaranteed bit-identical to the GPU path; policy says greedy
purity is not guaranteed while active (`GREEDY-PURITY.md` §130). Thread contention with the server's pinned
15 threads; keep one GPU job at a time and test with the real `--cpu-range`. NVFP4 (GGML_TYPE_NVFP4) is not
in this model; do not add it in the same change unless asked.

### FP4-L1 measurement outcome (2026-12-27)

Implemented as a WIP experiment on `~/llama.cpp` branch `wip/nemochonk-decode` (`78b161d82`) with scalar +
AVX2 MXFP4xQ8_1 kernels, planner/row-bytes support, `mmvq-moe` guards and unit tests (`test-moe-cpu-pool`
PASS, 0-ULP scalar/AVX2 parity).  On the NemoChonk MXFP4 pack the pool arms correctly (`qtype=6`,
`gpu_timeouts=0`) but **slows** plain decode (63.2 -> 60.7 t/s auto; 52.8-58.2 across forced shares/threads)
and MTP-3 (81.3 -> 79.5 t/s; 77.7 at `PCIE_FRAC=0.0`): the 84 %-hit decode cache leaves only ~143 MiB/token
of overlapped host fills while the per-MoE-op publish/wait kernels and wait/red_dst recompute add exposed
latency.  Refuted for this shape (see `MEASUREMENTS.md` §28); keep as WIP/reference only.  Note the corrected
§27.3: dense Q8_0 multi-token verify is already effectively weight-stationary, and routed token columns map
to different experts per rank slot, so FP4-L2's per-column sharing needs FP4-L3's expert grouping to help.

### FP4-L2: weight-stationary multi-token MXFP4 decode/verify

**Idea.** At the decode/verify band (`T` 2..8, including MTP width 4), read and decode each MXFP4 weight
block once and apply it to all token columns, instead of one token warp per column loading and decoding the
same weight independently. Keep the activation format Q8_1 and the per-token integer arithmetic unchanged so
each token's dot order stays bit-identical.

**External reference.** Caldera's decode window GEMM (`src/kernels/cuda/window_gemm.cuh`) stages a weight row
tile once per block and runs WMMA with the window's rows as columns (up to 16/64 rows), rather than reloading
weights per token. Its grouped expert path (`native_expert_grouped`, `src/kernels/cuda/iq_kernels.cu`)
decodes each weight part once and applies it to the group's entries in passes.

**Delivery work items (block 0006/0007, plus tests):**
- Add a weight-stationary multi-token MXFP4 MMVQ variant for the `MUL_MAT_ID` decode/verify band:
  currently `mul_mat_vec_q_moe` (`mmvq-moe.cu:69-180`) has `block_dims(warp_size, ncols_dst)` and
  `token_idx = threadIdx.y`, so every token column independently calls `vec_dot_q_cuda` on the same expert
  row. A new variant can keep one weight-row decode in registers or shared memory and loop tokens inside the
  warp, or use a small WMMA/`v_dot2` tile with token columns as N.
- First A/B on the exact op shapes with `llama-bench` / server MTP:
  - NemoChonk `MUL_MAT_ID` up `[768 -> 4096]` and down `[4096 -> 768]`, 512 experts, top-10, `ncols_dst`
    1, 2, 4, 8;
  - plain decode (width 1) must stay neutral or improve; verify width 4 is the target;
  - compare against current `mul_mat_vec_q_moe` with `GGML_CUDA_DISABLE_MMVQ_MOE_BAND=1` as control.
- If routed overlap is small (top-10 of 512), also cover dense/shared projections and other multi-token
  decode matmuls where the same weight is read for every token. Keep the dense `mmvq` path separate from
  the routed path; do not break `GGML_CUDA_MMVQ_ROW_CONCAT_*` or the 16-wide band invariants.

**Oracle / validation.** Per-token arithmetic identical to current MMVQ at widths 1..8 (oracle: fixed
tensor compare / `test-backend-ops -o MUL_MAT_ID`); greedy text unchanged on pinned and default arms; MTP
`plain == draft-mtp`; op-level timing at ncols 1/2/4/8; model `llama-bench` and server `tg` with
`--spec-draft-n-max 3`. Non-vacuity census line naming the multi-token kernel and ncols.

### FP4-L3: decode-width grouped NemoChonk MXFP4 FFN chain

**Idea.** At decode/verify width, the graph currently runs the generic chain: up `MUL_MAT_ID` -> fused
relu2+Q8_1 (when applicable) -> down `MUL_MAT_ID` -> weighted reduction -> latent RMS norm -> latent-up.
Caldera's NemoChonk path calls one grouped expert routine per layer (up rows -> relu2 + Q8_1 -> down rows)
with dependent/PDL launches, then fuses the latent weighted sum + norm. Try the same structure at T=1..8,
where the delivery's existing MMB xsplit fusion does not apply (`T >= 64`).

**Delivery work items (blocks 0006/0012/0016):**
- Implement a decode/verify-width NemoChonk MXFP4 routed fast path that:
  - groups `(token, expert)` pairs by expert (the helper already builds `bounds`/ids for the MMB path);
  - runs up rows with the same arithmetic as `mul_mat_vec_q_moe` or the chosen FP4-L2 kernel, fuses
    capped squared ReLU and Q8_1 quantization into the down input (skip the F32 SQR tensor when it has no
    other reader);
  - runs down rows and the weighted reduction; consider folding the latent weighted sum + RMS norm into
    one kernel (`latent_combine` analogue), and the shared-expert relu2+Q8_1 path;
  - uses PDL/dependent launch ordering where available so the down launch overlaps the tail of the up
    launch.
- Keep the unfused chain as `FEATURE=0` kill switch and as the oracle reference. Do not duplicate the
  existing `ggml_cuda_ffn_act_q8_1_try_fuse`/`mmb_ffn_act_q8_1` prefill machinery; add only the decode-width
  grouped seam.

**Oracle / validation.** Exact per-token logits/text against the unfused decode chain at width 1 and 4;
`MUL_MAT_ID` op oracle; MTP acceptance and output unchanged; census lines for groups, pairs, fused
activation/down, launches saved; server `tg` (plain and MTP-3) and `llama-bench` decode.

### FP4-L4: opt-in FP8-WMMA W4A8 prefill arm for MXFP4

**Idea.** Add an opt-in lossy prompt path using E4M3 weights + MXFP8 activations on gfx12 FP8 WMMA (383
TFLOPS reported on R9700 versus 317 TOPS for the delivery's INT8-WMMA path), with E2M1 -> E4M3 conversion in
registers and fused relu2 epilogue writing the next activation planes. This is a prompt-only experiment, not a
default.

**External reference.** Caldera's gfx12 MXFP8 expert kernels use `e2m1_bytes_to_fp8x4` /
`e2m1_seq8_to_fp8x8` and `wmma_f32_16x16x16_fp8_fp8_w32_gfx12` with UE8M0 per-32 scales
(`src/prefill/moe_fp4.cu:754-808`, `:1407+`). Note: on gfx1201 Caldera's MXFP4 prompt path itself falls back
to a scalar `dot_mxfp4_row` kernel (`src/prefill/moe_mxfp8.cu:1152-1270`); only gfx1101 has its W4 WMMA
helper. The delivery's existing exact INT8-WMMA MXFP4 grouped path is therefore the stronger baseline; do
not copy Caldera's scalar gfx1201 fallback.

**Delivery work items (blocks 0003/0006/0007/0016, opt-in only):**
- Add MXFP4 weights + MXFP8 activation (E4M3 + UE8M0 per 32) to the `GGML_CUDA_MMB_FP8` opt-in dense/routed
  FP8 path, or a dedicated `GGML_CUDA_MMB_MXFP4_FP8` switch, using gfx12 FP8 WMMA and the existing E2M1->E4M3
  conversion idiom; keep per-32 weight/activation scales multiplied after each block.
- Validate against the exact INT8 path at op level and on model prompt logits: expect a KLD point rather than
  bit identity. If it misses the 0.005 / 98 % delivery family-switch limits or is not materially faster at
  8K/32K/131K, record it as refuted. Do not make it default without maintainer decision and a numeric row.

### FP4-L5: NVFP4 plane layout and calibrated rounding (future packs)

**Idea.** For any future NVFP4 pack or requantisation:
- Repack NVFP4 blocks in place into a plane layout (codes plane first, then 512-byte tiled scale plane),
  byte-size neutral at 36 bytes per 64 values, so weight loads are aligned 16-byte and scale loads are
  coalesced 4-byte instead of interleaved block headers. Keep the per-matrix FP32 scale separate and fold it
  in the epilogue.
- Use input-statistics-weighted scale selection and GPTQ error feedback (layer-input correlation for
  gate/up, per-expert `h h^T` for down) in the converter/quantiser. Caldera reports Qwen4-35B-A3B KLD
  0.1191 -> 0.0966 and top-1 +~1 point at the same size/speed (`docs/precision/calibrated-nvfp4.md`,
  `tools/convert/checkpoint.py`, `nvfp4_gptq_cuda.py`). This is a size/quality lever, not a speedup for the
  existing MXFP4 file.

**Delivery work items.** Only if asked to add NVFP4 conversion/repacking or a calibrated quantiser; it does
not help the current NemoChonk MXFP4 file unless we re-quantise from another source. Keep it out of the
NemoChonk runtime campaign unless a new pack is being built.

### FP4-L6: FP4 KV cache (later, optional)

Caldera supports NVFP4 KV caches (E2M1 codes + E4M3 scale per 16 values, plus Hadamard rotation) at roughly
half INT8 size with about +0.006 KLD on its suite. The delivery currently has q8_0/q4_0/iq4_nl/f16/bf16/f8_e4m3
FA pairs. NemoChonk uses q8_0 KV with `--kv-window 65536` at 262K context; if deep-context KV bandwidth becomes
the limiter this is a future project, but it is a larger cross-block change with a quality cost and should not
precede FP4-L1..L3.

## Suggested measurement order (no GPU jobs in parallel)

1. **Baseline census (no code):** run the server shape under `-lv 4` (or `llama-cli -n 0`) and record:
   - `moe_cpu_pool:` lines (confirm MXFP4 declined today);
   - `GPU arena_resident` / expert cache hit/miss/eviction counts;
   - `llama-bench -p 512 -n 128 -r 2` plain decode and MTP-3 decode on the exact model/`-ncmoe 40 -lme mirror`;
   - pinned 8K text `77e8cc853f26`, production 8K `c9756d944848`, MTP 8K `plain == draft-mtp`.
2. **FP4-L1:** implement the qtype plumbing and a scalar/reference MXFP4 CPU kernel first, verify bits
   against ggml/reference, then the AVX-512 VNNI multi-token kernel; measure `MOE_CPU_MISS_POOL=auto`,
   thread count, and `PCIE_FRAC` sweep. This is the highest expected win for the real host-expert shape.
3. **FP4-L2:** weight-stationary multi-token MXFP4 MMVQ at widths 2/4/8, op-level A/B first, then MTP
   server decode. Keep width-1 neutral.
4. **FP4-L3:** decode-width grouped NemoChonk chain, exact oracle against unfused, then enable only if the
   profile shows a win.
5. **FP4-L4:** opt-in FP8-WMMA prompt arm, KLD point first, then prompt perf at 8K/32K/131K; refute quickly if
   the exact INT8 path is already equal or faster.
6. **FP4-L5/L6:** only on request or after L1-L4 are closed.

## Do not do (negative lessons)

- Do not use W4A4/FP4 activations for decode. Caldera's own Qwen4 measurement shows KLD 0.0718 -> 0.1074 and
  top-1 93.62 % -> 92.08 %; decode keeps 16-bit Q8/16-bit activations.
- Do not assume gfx1201 has native FP4 tensor cores. It does not; FP4 is storage/dequant feeding BF16/FP16/FP8
  WMMA or INT8 WMMA. The exact INT8-WMMA grouped path already in the delivery is the prefill baseline.
- Do not copy Caldera's gfx1201 scalar MXFP4 prompt fallback or its different-pack benchmark headlines. The
  delivery's existing INT8-WMMA MXFP4 path is a stronger starting point and is exact.
- Do not make the CPU-miss pool or an FP8 prompt path default without a numeric row and maintainer decision;
  `MOE_CPU_MISS_POOL` is already opt-in and greedy-purity restricted.
- Do not add a new delivery block, new CLI option or `TODO.md` item from these notes without maintainer
  approval.
