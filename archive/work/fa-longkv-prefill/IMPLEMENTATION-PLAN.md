# FA long-KV prefill — implementation plan (2026-12-30)

Ordered work packages for later sessions.  Read [`DESIGN.md`](DESIGN.md) first; this file assumes the
baseline and option analysis there.  Everything is **WIP only**: experimental code belongs on a
campaign branch in `~/llama.cpp` (or a patch under `archive/work/fa-longkv-prefill/patches/`), never in
delivery `patches/`, until the maintainer approves a promotion.

## Conventions / hygiene for every session

- **Box:** `radix`, one R9700 / gfx1201, ROCm 10.2, local work only (no `ssh`).
  Model: `/llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf`.
  Vulkan reference: `~/vanilla/llama.cpp/build-vulkan` at `96585a55b` (`GGML_VK_VISIBLE_DEVICES=1`).
  ROCm: `HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0`, built by `~/bin/build-llama-rocm` from
  `~/llama.cpp` (ccache on; keep one source path; do not use `EXTRA_CMAKE_FLAGS`).
- **Idle box, no parallel benchmarks** (AGENTS.md).  Timing arm: at least `-r 2` for anything quoted,
  record the command.  Use the exact user benchmark command in DESIGN §1 for the end-to-end gate.
- **`-lv` rule:** hash/text arms no `-lv`; census/mechanism arms `-lv 4` (never `-lv 3`).
- **Before any code change:** create a branch off r697 tip `1dce914f4` (e.g. `fa-longkv-exp`) in
  `~/llama.cpp`; keep `build-rocm` clean/rebuilt; revert failed experiments promptly (do not leave
  dead switches).
- **Measurement discipline:** op-level first (`test-backend-ops perf`, kernel census, VGPR/scratch
  from `rocprofv3 --kernel-trace` CSV fields `VGPR_Count`/`Scratch_Size`/`LDS_Block_Size`), then
  end-to-end `llama-bench`; a uniform prefill change is invisible to text, so use the prefill-logit
  gate.  Record the model, command, kernel/row, and raw numbers in `archive/work/fa-longkv-prefill/results/`.
- **Policy:** no new TODO item, no new delivery block, no new env var / option / default change
  without maintainer approval.  If a finding is small, fix it in the change in flight and report it;
  if it needs approval, ask before committing it.

## WP0 — WIP measurement harness and baselines (1 session, ~1-2 h)

**Goal:** make every later experiment judgeable at the Gemma4 shapes, not just end-to-end.

1. Create a WIP-only perf-case patch (not folded into delivery tests yet) or a small tool under
   `archive/work/fa-longkv-prefill/tools/` for `test-backend-ops perf` (or a standalone ggml harness) with
   these shapes:
   - `FLASH_ATTN_EXT` head 512 / GQA 8 / 2 KV heads / 16 Q heads, q8_0 K and V, `nb=512` and
     `nb=2048`, `kv=16384` and `kv=65536`, derived mask and packed causal mask, fullmask control;
     also `nb=1`/`nb=4` decode for the same shape.
   - `FLASH_ATTN_EXT` head 256 / GQA 2 / 8 KV heads / 16 Q heads, q8_0, `nb=512`, `kv=1024`,
     `16384` (SWA / long).
   - `MUL_MAT_ID` Q4_0 `n_expert=128, n_used=8`, gate_up `m=1408, k=2816` and down `m=2816, k=704`
     at `n=1`, `n=8`, `n=512`.
   - `MUL_MAT` Q4_0 at model shapes (`2816×2816`, `8192×2816`, `2048/2112×2816`, `2816×2112`) at
     `n=1` and `n=512`; `MUL_MAT` Q6_K `m=262144, k=2816, n=1` (lm_head).
2. Record baselines on r697 (`build-rocm`) and the vanilla Vulkan build (`build-vulkan`) for every
   shape in `results/wp0-baseline.md` (TFLOPS / µs, plus `rocprofv3` VGPR/scratch for the HIP FA
   kernels).  Do not compare only the end-to-end number.
3. Record the current `ROCm` kernel census at d0 and at d16384 for the exact benchmark command in
   `results/wp0-census.md` (already started in DESIGN §2.1/2.5; keep the commands and CSVs under
   `results/` or a cache path referenced in the record).
4. Establish the calibrated Gemma4 in-domain KLD base for this campaign (`prompts/fa-family-switch-gemma4-26B-A4B.txt`,
   `--ctx 2048 --chunks 3 --kv q8_0`, or as close as the radix cache allows) under
   `~/.cache/rdna-boosts/gates/fa-longkv/`; record the exact `llama-perplexity` command.  This base
   is needed for every family-switch decision in WP1/WP2.

**Exit:** `results/wp0-baseline.md` + `results/wp0-census.md` exist; every later WP can quote an
op-level number at the Gemma4 shape and a matching end-to-end point.

## WP1 — Exact, low-risk wins first (1-2 sessions)

**Goal:** capture the arithmetic-neutral gains before the new kernel.

### WP1.1 Native q8_0 prefill read policy (head 512 / deep KV)

**Observation (DESIGN §2.1):** `launch_fattn` in `ggml/src/ggml-cuda/fattn-common.cuh` sets
`native_width = (!kv_rows_prefill && Q->ne[1] <= 8) || !prefill_stages`, with
`prefill_stages = !GGML_CUDA_CC_IS_RDNA3_5(cc)`.  On RDNA4 every prefill (`Q->ne[1] > 8`) therefore
stages q8_0 K/V into a whole-prefix F16 arena and the FA kernel reads F16 tiles, even though the
native q8_0 read path is compiled and bit-identical.  `GGML_CUDA_FA_STAGE_MAX_MB=1` (diagnostic
fallback) gives +7.8 % at d16384 and +12.2-13.5 % at d65536 on Gemma4, and KLD `-0.000000 / 100.000 %`
against the default base.

**Task:**
- Measure the native-read policy on the delivery's canonical models as well as Gemma4 (the existing
  comment says staged won at pp150k on another shape; find the real crossover by head size / KV type
  / depth).  Candidate shape rule: keep staged for small-head models where it measured a win, use
  native for head>256 or q8_0 at long KV (or a simple `n_kv`/head threshold).
- Implement the shape-aware policy in `launch_fattn` (same arithmetic — `kv_native` path already
  exists; no new env var unless the maintainer approves a diagnostic switch; do not repurpose
  `GGML_CUDA_FA_STAGE_MAX_MB` as a supported knob without documenting it).
- A/B on Gemma4 at d0/d16384/d65536 (pp512/pp2048/pp8192) and on at least one other canonical model
  (e.g. Qwen3.8-27B Q8_0/q8_0 KV or a head-256 model) to prove no regression.
- Numeric proof: `llama-perplexity --kl-divergence` vs the r697 base (and/or `test-logits-width-probe`),
  expect bit-identical/0.000000; `test-backend-ops test -o FLASH_ATTN_EXT` for hsk512/q8_0.

**Exit:** shape-aware policy patch, A/B record, bit-identity evidence; Gemma4 deep prefill recovers
~8-13 % without a single numeric digit moving.  This is an exact convenience change, still report
before any delivery fold.

### WP1.2 Head-512 generic-row exact config experiments

**Files:** `ggml/src/ggml-cuda/fattn-mma-f16.cuh` (`ggml_cuda_fattn_mma_get_config_rdna`, the
RDNA4 head-512 / ncols 32 row), `fattn.cu` dispatch (`ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2`).

**Experiment matrix (record VGPR/scratch/spills + op TFLOPS at kv=16384/65536 + end-to-end):**
- Exact-preserving: `Q_in_reg=false` with the same `(128,2,32,128,128,64)` — already known slower in
  the predecessor; keep as a control.  Test `occupancy`/`__launch_bounds__` and explicit RDNA4
  scheduling fences (`GGML_CUDA_FATTN_MMA_SCHED_FENCE` already exists for RDNA3_0; extend to RDNA4
  where it cannot change results) without altering `nthreads`/`nbatch_fa`/`K2`/`V2` if the reduction
  order must stay exact.
- Family-switch candidates: sweep `nthreads` (128/256), `occupancy`, `nbatch_fa` (32/64),
  `K2`/`V2` (32/64/96/128), `Q_in_reg`, `nstages_target` (1/2 but HIP has no cp_async today).  The
  predecessor's fastest prototype was `(256,1,64,96,64,64,1,false)`; also test `K2=V2=64` and
  `256,1,64,64,64,64,1,false` and native q8_0 read together (WP1.1) at kv=65536.  Any row that
  changes `nbatch_fa`/`K2`/`V2`/`nthreads` is a family switch and owes the calibrated KLD gate
  (`scripts/gate-prefill-logits.sh --family-switch --ab "<kill switch>"` with a same-kernel ubatch
  control) before default-on; record it in `results/wp1.2-row-<id>.md`.
- Do not flatten the kernel without op-level A/B.  Do not touch the head-256 band rows.

**Exit:** either an exact row improvement or a clearly documented family-switch row with op/end-to-end
gains and a passing family-switch KLD record; otherwise record the negative result and move to WP2.

### WP1.3 Bit-identical block ordering / cache hints (if it pays)

**Files:** `ggml/src/ggml-cuda/fattn-mma-f16.cuh` / `fattn-common.cuh` launch grid and the native
q8_0 loader (`flash_attn_ext_f16_load_tile_native`).

**Hypothesis:** at kv=65536 the head-512 KV working set (~142 MiB q8_0 per layer) exceeds L2; the
29 vs 42.5 TFLOPS gap is latency/L2 reuse.  Test, in this order:
1. **Grid/block order:** swizzle the Q-tile/head block mapping (e.g., all Q tiles of one KV head
   contiguous, or persistent-style wave ordering) so blocks sharing the same KV range run together.
   Block order alone cannot change values; verify bit-identical text/KLD.
2. **Cache hints:** non-temporal/streaming or L2-persist modifiers on K/V loads in the native q8_0
   loader; check AMD compiler/cache builtins available on gfx1201 and measure both kv=16K and 65K.
3. **Occupancy / scheduling barrier:** compare `__launch_bounds__` and `sched_barrier` placements
   against the config matrix; record VGPR/scratch.
Only keep changes that move op TFLOPS at kv=65536 without a kv=16K regression; a block-order/cache
change is exact and does not need a family-switch gate, but still run the op correctness + width probe
+ end-to-end A/B.

## WP2 — Dedicated head-512 / GQA-8 prefill kernel (primary kernel work, 2-4 sessions)

**Goal:** generalize the proven `fattn-prefill-rdna4` design to the 5 global layers and close the
deep prefill gap to parity with Vulkan.  Target: `pp8192 @ d65536` within 2 % of Vulkan (or ahead),
with `pp512/pp8192 @ d16384` at parity, and no regression on the existing Qwen3.8 / head-256 GQA-6
path.

**Files:** `ggml/src/ggml-cuda/fattn-prefill-rdna4.cu` and `.cuh` (template/generalize `PP_D`,
`PP_GQA`, `PP_NW`, `PP_BQ`, `PPQ_*` sizing), `ggml/src/ggml-cuda/fattn.cu` dispatch
(`ggml_cuda_flash_attn_ext_prefill_rdna4_applies` / call site around lines 2106/2150).

**Design recap (DESIGN §3 A1):**
- Current kernel is `PP_D=256`, `PP_GQA=6`, `PP_NW=12` (192 rows = 32 tokens × 6 heads), `PP_TILE=32`,
  Q in f16 fragments (`PP_D/16` half8), O accumulator `PP_D/16` half8, next-tile `ppq_load` into
  registers while current tile WMMAs run, KV parts of `GGML_CUDA_PREFILL_CHUNK` (6144) with f32
  log-sum-exp merge.
- For `PP_D=512`, `PP_GQA=8`: Q-in-regs (32 half8 = 128 VGPR) + O accumulator (32 half8 = 128 VGPR)
  exceeds the 240-VGPR budget.  Implement **A1a: Q in LDS** first: add a shared `sQ` (or load Q from
  the existing Q global/LDS stage per WMMA) and keep the S^T/PV layout, GQA rows, f16 O and the
  next-tile quant prefetch.  Check `PP_ROWS = PP_NW*16` with GQA 8: `PP_NW=12` gives 24 tokens/block
  (`PP_BQ=24`), `PP_NW=8` gives 16 tokens; `PP_GQA=8` means `PP_ROWS % PP_GQA == 0` holds for
  multiples of 2 tokens.  Resize `PPQ_KP`/`PPQ_VP`/`PPQ_MP` and `ppq_raw` for D=512 and check the
  register budget (keep ≤ 240 VGPR, target 0 spills; use `rocprofv3` CSV VGPR/Scratch and
  `__launch_bounds__`).
- **A1b fallback:** if Q-in-LDS cannot fit or regresses, evaluate D-split across two passes/blocks or
  a per-warp split sharing S/P through LDS; cost extra FLOPs/LDS traffic and must be measured
  against A1a before choosing.
- **Dispatch:** extend `ggml_cuda_flash_attn_ext_prefill_rdna4_applies` for `head 512 / GQA 8 / q8_0`
  (and decide f16/q4_0 scope; keep other shapes on generic WMMA).  Use the existing
  `GGML_CUDA_PP_ATTN` kill switch initially; if a new knob/name is needed it is an env/option change
  and needs maintainer approval + `ENVIRONMENT.md`/`DIAGNOSTIC.md` docs at promotion.
- **Do-not list:** do not change the existing head-256 GQA-6 row's behavior/default without A/B; do
  not lower precision / drop the f16 O accumulator or use lossy approximations; do not touch
  `patches/` or create a block.

**Validation (all required for a candidate):**
- Op correctness `test-backend-ops test -o FLASH_ATTN_EXT -p 'hsk=512,hsv=512'` and the Gemma4
  head-512 shapes (including derived mask + packed mask, partial query blocks, KV parts > 6144).
- Op perf at kv=16384 and kv=65536 (fullmask + model mask); record TFLOPS and VGPR/scratch.
- Numeric: `gate-prefill-logits.sh --family-switch --ab "GGML_CUDA_PP_ATTN=0"` on the Gemma4
  in-domain calibrated point (base + same-kernel ubatch control); `test-logits-width-probe` PASS;
  same-seed greedy text; MTP four-axis (`none == draft-mtp` at least for text axes) if decode/verify
  path is untouched by the kernel, still run `llama-batched-bench -npl 1,4,8`.
- End-to-end: exact DESIGN §1 command; target `pp8192 @ d65536` within 2 % of Vulkan, all other
  prefill points within 2 %, decode unchanged.  No regression on the canonical Qwen3.8 / head-256
  models (run at least the Qwen3.8-27B q8_0 prefill point and a head-256 GQA-6 shape).

## WP3 — Long-KV microarchitecture experiments (if WP2 leaves a residual; 1-2 sessions)

Only if the head-512 kernel still trails Vulkan at kv=65536 after WP1/WP2:
- Explicit double-buffered LDS staging / prefetch for the generic WMMA loader (register-light:
  pipeline only the raw q8_0 bytes into the next tile; use the dedicated PP kernel's `ppq_load`
  pattern as the reference).  Watch VGPR/scratch.
- Split-KV partial blocks + combine for prefill (if parallelism/latency is the limit at very long
  KV, not just L2); test overhead at d16384/d65536.
- Persistent / wave-aware scheduling with `gridDim` swizzle; L2 cache behavior via `rocprofv3`
  counters if available (`--pmc`, kernel replay) or timing A/B.
- Record all negative results; do not leave dead switches.

## WP4 — Fusion and scheduling parity (cross-cutting; 1-2 sessions initial, then incremental)

**Goal:** close the shallow/decode gap by measuring the fusion/launch delta first, not by porting
blindly.  Reference: DESIGN §2.3 and §2.5.

1. **Fusion census (WP4.1).**  Build a WIP-only fusion/launch census on Gemma4:
   - Use `GGML_CUDA_FUSE_TRACE=1`, `GGML_SCHED_DEBUG`, and/or add a small WIP stats export
     analogous to Vulkan's `ggml_backend_fusion_*` hooks (or a script that maps the kernel trace
     names back to graph fusion decisions).  Produce per-layer launch counts per class for one
     prefill 512-token pass and one decode step, and compare with the Vulkan `test-fusion` table in
     DESIGN §2.3.
   - Record which Gemma4 patterns are already fused in HIP (`rms_norm3`, `rms_norm_hub`,
     `rms_norm_mul_rope`, `rms_rows`, `topk_moe`, `moe_weighted_reduction`, `unary_gated`, ...) and
     which remain separate (`softcap_f32`, `k_bin_bcast`, `k_set_rows`, unfused norm chains, etc.).
2. **Exact fusions (WP4.2).**  Implement the highest-value missing patterns, exact-first:
   - lm_head final softcap (`scale/tanh/scale`) into the `MUL_MAT` epilogue (Vulkan
     `MUL_MAT+SCALE+TANH+SCALE`); this is F32 elementwise on the matmul output — verify bit-identity
     against the unfused chain or treat as a family switch if rounding differs.
   - Gemma4 norm/residual/scale chains that the census shows are unfused in HIP; prefer extending
     existing fused kernels (`norm.cu` rms_norm3/4/hub/rows, `ggml-cuda-try-fuse.cu`) rather than a
     generic codegen system.  Every fusion must have an op-level value oracle (CPU reference /
     `test-backend-ops` fusion fixture or a byte/census oracle) and, if it changes arithmetic order,
     a family-switch KLD record.
   - MoE prefill down-weight MUL/expert-sum: ours already has `mul_mat_scale_id` +
     `moe_weighted_reduction`; check whether a fused prefill form (analogous to the decode
     `red_dst`/`lean` fold) can eliminate the extra read/write without changing order; benchmark
     `MUL_MAT_ID` shapes at `n=512` first.
3. **Scheduling / launch overhead (WP4.3).**  Measure HIP graph node/launch count per decode pass
   and whether `ggml_backend_cuda_graph_optimize` keeps Gemma4 fusion chains together; compare the
   `GGML_CUDA_DISABLE_GRAPHS=1` and `GGML_CUDA_GRAPH_TRACE=1` censuses.  Only if launch overhead is
   material consider a generic epilogue-fusion mechanism for HIP; that is a large refactor and is
   out of scope for the first implementation pass.

## WP5 — Residual decode / pp512 kernels (after WP4 census; 1-2 sessions)

Add op perf cases for the model shapes (WP0) and address only measured losses:
- MoE Q4_0 gate_up/down shapes (n=1/8/512) vs Vulkan's `MUL_MAT_ID_VEC`/`MOE_DOWN_SUM`; keep the
  existing r697 exact lean/red_dst paths; no width-purity break (Q4_0 band uniform across widths 1..8;
  `test-logits-width-probe`).
- Dense Q4_0 model shapes at n=1 and n=512; check `mul_mat_vec_q_ksplit` launch/split config,
  occupancy, and whether the Q6_K lm_head is bandwidth-limited (near ~600 MiB/token read).
- SWA head-256 GQA-2 decode (`flash_attn_tile` + separate `combine_results`) and prefill: consider a
  single-dispatch attention path or a dedicated head-256/GQA-2 PP kernel if the op matrix shows a
  win; do not regress the existing band rows.
- Small kernels in the decode graph: quantize/set_rows/fwht/softcap/copy/fill overhead; measure
  host dispatch time separately (`GGML_CUDA_GRAPH_TRACE`/`hip-trace` or a timing census) before
  optimising.

## WP6 — Integration, numeric register and promotion preparation (only after maintainer approval)

When a candidate is ready and the maintainer approves promotion:
- Split changes into the existing delivery blocks by last-touch ownership (no new block/renumber
  without explicit approval; use `scripts/fold-into-blocks.py`, never `recut-chain.py` for a fold).
- Update `scripts/numeric-defaults.tsv` with the mechanism's class (`exact` / `family-switch` /
  `exception`) and exact gate command/result; update `INVARIANTS.md`, `GREEDY-PURITY.md`,
  `patches/README.md`, `ENVIRONMENT.md`/`DIAGNOSTIC.md` if any variable/knob is added/changed,
  `CONTRIBUTORS.md` if any external contribution is involved, and `WORKLOG.md` at the promotion day.
- Run the full release gate ladder from `MANIFESTS.md`/`AGENTS.md`: `validate-set.sh`, clean build,
  `check-shlib-symbols.sh`, `check-gpu-faults.sh`, prefill-logit gates (including family-switch
  controls), FA op matrix, width probe, greedy/coherence, MTP four-axis, `llama-batched-bench`,
  optional cross-model checks; note `radix` is one GPU so multi-device/cross-arch arms remain owed
  unless run elsewhere (and this session's rule says keep work local).
- Do not tag/push/refresh the fork without the maintainer's release instruction.

## Validation matrix (quick reference)

| what changed | op oracle | numeric oracle | end-to-end |
|---|---|---|---|
| native q8_0 prefill read policy | FA hsk512/q8_0 op correctness | calibrated KLD `0.000000/100 %` (bit-identical) | Gemma4 d16384/d65536 + canonical model A/B |
| head-512 config row / PP kernel | `test-backend-ops test -o FLASH_ATTN_EXT -p 'hsk=512,hsv=512'`, new shape cases; VGPR/scratch | `gate-prefill-logits.sh --family-switch --ab "<switch>"` (Gemma4 in-domain base + ubatch control), width probe, greedy text, MTP four-axis if relevant | exact DESIGN §1 command; Qwen3.8/head-256 regression checks |
| block order / cache hints / exact fusion | bit-identical op outputs + width probe | calibrated KLD `0.000000/100 %` | Gemma4 d0/d16384/d65536 + one other model |
| fusion that changes order | op value oracle / `test-backend-ops` fusion fixture | family-switch KLD record + width probe | end-to-end + canonical regression |
| decode/MoE/dense kernel change | `MUL_MAT`/`MUL_MAT_ID` op matrix + `test-logits-width-probe` | calibrated decode-width KLD (ub8/ub4) and greedy | Gemma4 tg d0/d16384/d65536 + batched-bench |

## Stop / ask conditions

- Any new delivery block, renumber, new env var/option or default-policy change: ask the maintainer
  first (AGENTS.md).
- A candidate that needs lossy precision or a numeric exception beyond the family-switch limits
  (mean KLD > 0.005 / same-top-p < 98 %): stop and report the numbers; do not enable by default.
- A shape change that regresses another canonical model or a non-AMD build path: stop, keep the
  change shape-gated (head-512 / RDNA4) or drop it.
- If the head-512 dedicated kernel cannot be made to fit (spills/occupancy/LDS) after A1a/A1b, record
  the resource model and ask whether to accept a family-switch WMMA row plus the native-read exact
  win as the deliverable for this campaign.
