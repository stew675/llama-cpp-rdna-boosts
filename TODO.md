# rdna-boosts TODO / follow-up tracker

Cross-project tracker so important state survives context compaction.

## Using this file

**Forward-looking only.**  This file lists open work, items waiting on someone else, accepted limitations
and parked ideas.  **A closed or resolved item is not kept here** — it is one dated entry in
[`WORKLOG.md`](WORKLOG.md) — today's entries at its top, earlier days under `archive/worklog/` — plus the
campaign record that entry points to (`archive/work/<campaign>/`).
Details never live here: they live in `AGENTS.md`, `patches/README.md`, `MANIFESTS.md`, `WORKLOG.md`,
`GREEDY-PURITY.md`, `ENVIRONMENT.md`, `wip/*` and `benchmarks/`.

**How this file is organised.**  The **index table** is the only list: every **OPEN**, **PARKED** or
**WAITING** handle appears there exactly once, in handle order, and nothing else does.  **A row is a pointer**: a
short subject, its kind and its status, plus `— §NNN` when the item needs more.  The evidence, the numbers, the next
actions and the re-entry condition live in that row's `### NNN.` section under *Open Item Details*, in the same
handle order.  A row never states a status its section disagrees with, and a closed item leaves both (the record is
a `WORKLOG.md` entry plus the campaign it points at).

**Accepted limitations** — deliberately not fixed, do not re-report — come last, as `### #NNN — subject`
entries, and they are **not** rows: an accepted limitation is not open work, so listing it in the table would
be the one place a "status" could read as a task.  The handle stays in the heading where one was ever
allocated (a dated record that cites it still resolves, and a re-entry condition needs a name); an entry that
never had one says `### No handle — …`.  Each entry names its re-entry condition, where it has one, and the
records it points at (`WORKLOG.md`, the campaign, the `benchmarks/` or `archive/work/` file).

**Numbers are never reused.**  `#NN` is a permanent handle: an old `WORKLOG.md` entry that cites `TODO #74`
still means the same subject after that item is closed and removed from this file.  New items append.


## The open list

**Next free handle: `#502`** — take this number for a new row and increment this line.  It is a bookmark, not an
item: it has no row and no detail section, and the number is a real handle the moment a row takes it.

| # | subject | kind | status |
|---|---|---|---|
| **378** | the two-arm server corrupts output under heavy concurrent load | beta candidate / correctness | **OPEN** — suspect 1 (the attendance pool's stale pages) is fixed at r363; suspect 2 (the pair itself) still needs a reproducer — §378 |
| **441** | a `promote-patch.py` tool that executes a promotion re-cut's mechanics from a hand-written placement table | tooling / parked | **PARKED** — the placement judgement stays manual; two automation attempts failed on it — §441 |
| **472** | native FP8 E4M3 for RDNA4: an FP8 weight type (`GGML_TYPE_F8_E4M3`) plus its WMMA GEMM, the activation staging, `GET_ROWS` and the HF conversion path | parked project (feature) (`wip/fp8-support/`) | **PARKED** — builds and is RDNA4-gated, gate 2 fails (0.69x Q8_0); nothing in `patches/` — §472 |
| **495** | evaluate a lossy 8-bit wire for mixed-architecture all-reduce (`q8ce` equivalent for the `mixedce`/`multi-ar` mixed path) or record it as an accepted limitation | feature decision / mixed-arch all-reduce | **OPEN (deferred on mixed-pair hardware)** — reporter suggested enabling q8ce on multi-arch all-reduce; the mixed domain currently runs `multi-ar` or `mixedce` with bf16 (or `GGML_CUDA_AR_MIXED_CE_WIRE=fp32`), and `GGML_CUDA_ALLREDUCE` arms are refused there; assessment 2026-12-22: mixedce fallback cannot host q8 without new generic backend ops, a module-only q8 port needs mixed-pair validation; keep exact-wire for now, and develop/validate the module-side q8 wire later when the 7900 XTX (gfx1100) is moved into the single-R9700 box for a real mixed pair (not now) — §495 |
| **496** | extend the r621 RDNA3.5 MXFP4/k-quant/FFN-activation optimizations to RDNA3 and RDNA4, using r621 as the guide | follow-up optimization sequence | **OPEN** — r621 landed the RDNA3.5-scoped exact dense k-quant INT8-WMMA path, routed MXFP4 exact path and fused FFN activation/Q8_1 cache; port and validate each layer on RDNA3_0/RDNA4 against each arch's OWN stock baseline first — §496 |
| **498** | pre-existing gemma4 prune `copy_mask` null-buffer abort in `test-llama-archs` (reachable via the derived-kq-mask path) | correctness / pre-existing issue | **OPEN** — `test-llama-archs -a gemma4` aborts at `gemma4.cpp:654`; `LLAMA_KQ_MASK_DERIVED=0` passes 10/10; re-entry of closed #384 / `INVARIANTS.md` r485 item 4; not the known 3-GPU crash — §498 |
| **499** | validate `gate-uma-experts.sh` on `halo` (gfx1151 APU) for the HOP-10/loader-prefetch change | validation gap / hardware-specific | **OPEN (waiting on APU box)** — local gfx1201 is discrete; `38eff1303` skips startup mmap prefetch when MoE experts are host-resident; the GTT-store gate is the APU-specific arm — §499 |
| **500** | validate the new server `pool_groups` / `pool_unit` embeddings API with the added Python unit test or an equivalent end-to-end arm | test coverage / server | **OPEN** — `aa23e8815` auto-merged; `gate-embeddings.sh` covers only the `n_embd_out_impl` row-width contract — §500 |
| **501** | Linux-side validation of the CPU-miss MoE expert pool before default-on promotion (PR #657 follow-up) | validation / feature default-on promotion | **OPEN** — `MOE_CPU_MISS_POOL` is opt-in default OFF at r648; Linux-side matrix (128K coherence, two-slot/server concurrency, `-sm layer`/`-sm tensor`, MTP parity, prefill role, default-on records/gate) is ours to run; Windows arms stay with the submitter; combine results before the default flip — §501 |

**Two allocation mistakes are on the record, and both are left in place because renumbering would break the dated
records** (the commit messages that cite them are immutable).  The r187-r189 sessions allocated `#190`-`#196` (and
`#218`) as if the sequence had run past `#119`; they are `#120`-`#127` wherever the file was later corrected.  The
2026-11-02 session allocated `#268`/`#269` out of sequence in the same way.  Neither set is reusable.

---

## Open Item Details

One `### NNN.` section per row above, in handle order: what the item is, the evidence and numbers behind its
status, the next action, and its re-entry condition.  A row needing none of that has no section here.

---

### 378. The two-arm server's corruption under heavy load — SUSPECT 1 is the attendance pool's stale pages (fixed at r363)

**What the row is.**  The two-arm server is FROZEN and not delivered: `archive/work/prefill-decode-arms/artifact-r382/`
is its code reproduction and `wip/prefill-decode-arms-v2/` is the campaign that would replace it.  Under heavy
concurrent load it corrupts its own output, and that is the campaign's last known open defect — which is why the
artifact ships as a BETA rather than as a block.  **Re-entry:** any pair run whose text differs from the
single-context server at the same seed, or a `state-split`/`arms` gate failure that is not reproducible on the
pair-off arm.

**The observation (2026-11-24).**  Pair ON, pushed hard: output corrupted.  No reproducer, no captured failing run,
no localisation; the same build passes its crash/split-state/text/gate ladders.  It is why the artifact ships BETA.

**SUSPECT 1 = the delivery's pool, not the pair (r363, 2026-11-25).**  Block 14's writer rule re-filled a resident
pool page only when the batch that wrote it also RESOLVED (the decode band), so a batch that wrote the KV mirror
without resolving — a prefill chunk, the QSA dense/shortcut arm — left the resident copy holding the PREVIOUS
request's bytes, and the pool served them (GitHub PR #369, `WORKLOG.md` 261125.010, `INVARIANTS.md` r363).  A
two-arm server under concurrent prefill + decode re-prefills cells another slot left resident constantly, so the
shape fits without any pair-specific race.  **The pool was ENABLED in the corruption run:**
`LLAMA_KV_REGION_POOL=N` / `--kv-region-pool N` is the same switch as `--kv-attendance-pool on` — the numeric size
is accepted and IGNORED since r247, the placement is not — and this box's Flash-Next IQ4_NL `runme` sets
`LLAMA_KV_REGION_POOL=32768`.  Measured on the delivery alone: two requests over a shared prefix read 225-228 M
mismatching words on the r362 tree with a wrong answer, `bad 0` and the resident-sparse arm's text with
`ggml_kv_pool_drop`; 217 M on gfx1100 (`fingon`), same fix, same equality (`WORKLOG.md` 261125.011).  So the pool
alone is SUFFICIENT to corrupt an answer.

**SUSPECT 2 lost a mechanism at the r369 port (2026-11-27, `WORKLOG.md` 261127.023).**  The pair no longer shares the
staged transport: `llama_context_disable_staged_transport()` puts both arms on the plain whole-table/gather transport,
because r369's pipeline slots, transport region and Meta ring are backend state booked per scheduler — so the
slot-aliasing and the release race are gone *by construction*.  That removes a whole candidate mechanism for a
two-arm-only corruption, and a re-test should start from the ported artifact (nothing published was ever affected,
and the port also measures 33 % faster prefill on the pair's host-expert arm).

**THE EXPERIMENT that closes or splits this item** (the artifact applies strictly on the r363 tree — applied tree
`c1d50b664`; `archive/work/prefill-decode-arms/artifact-r382/README.md`): build r362+beta and r363+beta, run the load shape that
corrupted with `--kv-attendance-pool on LLAMA_KV_POOL_VERIFY=1` on both, and read the teardown `bad` counter plus
the same-seed text against the pool-off arm.  r362 `bad > 0` and r363 `bad 0` with identical pool-off text means
the corruption was this defect; what remains is SUSPECT 2 — a pair defect with no reproducer.  **Record the shape
with the run** (request pattern, `-np`, `-c`, `cache_prompt`): that record is what this item has always lacked.

---

### 441. A `promote-patch.py` tool for folding a contribution into the blocks — the mechanics, not the judgement

**What it is.**  Promotion is the one release step still done by hand: split the contributor's rebased diff into
hunks, place each hunk in the block that owns the line it edits, `git add -A` + amend with the committer date
stamped from the author date, and verify the tip tree.  r437, r440 and r441 each re-derived it (~40 min of
mechanics per promotion, plus one abandoned attempt at r440 and two wasted runs at r441).  `MANIFESTS.md` ->
*Promotion re-cut* now carries the recipe; a script that executes steps 3-4 (given the placement table) would
remove the rest.

**Why it is not written yet.**  Two automation attempts on r441 failed on the same thing: "the earliest rung whose
text the hunk matches" is *not* a safe automatic rule -- the merged `ssm_beta_alpha` fold's hunks match block
`0010`'s text, but placing them there makes block `0011`'s patch stop applying (it rewrites the same region), so
the chain has to be rebuilt by hand-verified placement.  A useful tool therefore takes the placement table as
input (the judgement) and owns only the mechanics: split, order, late-fallback, determinism, tree verification,
and the `hunk -> rung` table for the block notes.  The failed `--check` runs are in this entry's WORKLOG.

**Acceptance.**  Fed r441's own table it reproduces tree `d16de8fc` byte for byte, and its placement table matches
the shipped `patches/README.md` notes.

---

### 472. Native FP8 E4M3 for RDNA4 — a weight type, parked behind a GEMM regression (campaign `wip/fp8-support/`)

**Why it exists.**  Single-request prefill is 70-81 % `mul_mat_q`, so the vLLM gap is a GEMM problem, and the int8
MMQ is epilogue-bound (~57 TFLOPS against Q8_0's 83 and F16's 107).  FP8 tensor cores need no int8 dequant epilogue;
gfx1201's fp8 WMMA peak is ~171-370 TFLOP/s-class against the int8 MMQ's ~41.5 T-MAC/s.  llama.cpp has **no FP8
weight type at all**, so today's "75 % of vLLM" comparison is engine *and* precision — and the `cllm` port already
measured **+13-17 % prefill over Q8_0** on a 4B / gfx1201.

**What exists.**  `wip/fp8-support/patches/` = the original 23-commit `cllm` series (provenance, `~/cllm` tip
`7c17faffc`); `patches-rebased/` = 13 commits / 37 files / +5374-12 on the r9 base, with the 10 superseded commits
(chunked GDN, ssm-conv, perf docs — block 02 ships a newer GDN) dropped.  The campaign's own files are
`README.md`, `PLAN.md`, `HANDOVER.md` and `RESULTS-2026-09-26-rebase-gate.md`.  The port is `GGML_TYPE_F8_E4M3` (43),
`ggml-cuda/fp8.cu` (`mul_mat_fp8_wmma`: CTA 128x64, 8 warps, `GROUP_M=4` pid swizzle, 16x16x128 tiles,
register-staged, repacked weights; `quantize_fp8` staging and a `dot4` GEMV for decode), HF `safetensors` loading,
the `--outtype fp8_e4m3` converter, a CPU quant + `GET_ROWS` (bit-exact vs CPU) and RDNA4 gating (compile-time
`RDNA4` + runtime `CC_IS_RDNA4`, scalar fallback otherwise).

**Where it stopped (gate 2 fails).**  4B, `pp512`, gfx1201, same box: Q8_0 **8146 ± 221** against `F8_E4M3`
**5607 ± 15** — 0.69x where `cllm` had 1.16x.  The delivery's MMB/GEMM work had meanwhile taken Q8_0 up 32 %
while the fp8 WMMA path did not follow it, so what inverted is the ratio, not the fp8 kernel.  The fp8 path runs
~65 TFLOP/s against the ~77 the old notes recorded on the same source, and `fp8_repack_weights` takes 7.3 % as if
it ran per call (it is meant to be a lazy one-time layout change cached on the context).

**Next actions** (`wip/fp8-support/PLAN.md`, in order).  (1) Interleaved A/B of `mul_mat_fp8_wmma` on the re-based
tree against `~/cllm` at the same `pp512`, to isolate codegen from launch configuration; (2) fix/confirm the repack
caching (target its 7.3 % to ~0); (3) re-run the 4B gate (fp8 must beat Q8_0 again); (4) only then convert
`/llm/models/Qwen3.8/27B/FP8/` and measure `pp8192` against the int8 baselines (Q8_0 1371 / Q6_K 975 / Q4_K_XL
1254 t/s), which is the number that decides the campaign; (5) lift AITER's gfx1201 `A8W8_BLOCKSCALE` tiles /
`GROUP_SIZE_M` / `kpack` (target `mul_mat_fp8_wmma` >= 110 TFLOP/s effective; AITER's Triton reaches 121-137 against
our 77-98).

**Risk / the correctness cliff.**  HF fp8 (per-tensor/per-channel weight scales, dynamic per-token activations) ->
the 128-block `block_f8_e4m3` grid, where a wrong scale mapping produces plausible-but-wrong text.  The oracle is
PPL against the vLLM fp8 record (fp8 6.2250 vs Q8_0 6.2464) plus the prefill-logit KLD, never a text hash alone.

**Not the same thing as r503's FP8 GEMM.**  This row is a weight type and a model-conversion path.  The r503
opt-in `GGML_CUDA_MMB_FP8` E4M3 dense GEMM (default off) is a compute path for int-quantized weights and does not
supersede it.

**Record.**  This section replaces the deleted `#116` body (2026-12-11, no `WORKLOG` entry); re-issued as **`#472`**
at the maintainer's instruction 2026-12-13 (`WORKLOG.md` 261213.002) — the subject is parked, not dead.  The
campaign record lives in the `wip/fp8-support/` directory, which `AGENTS.md`'s WIP rules keep out of the delivery.

---

### 495. evaluate a lossy 8-bit wire for mixed-architecture all-reduce (`mixedce`/`multi-ar`)

**What the row is.**  The reporter noted that `q8ce` is a no-op on their mixed-architecture `-sm tensor` build and
suggested either updating `HIGH-SPEED.md` or enabling q8ce for multi-architecture all-reduce.  Today the mixed-arch
comm domain (`patches/0016`, r454/r461) runs the `multi-ar` module when available, else `mixedce` over a peer DMA
with a bf16 wire (`GGML_CUDA_AR_MIXED_CE_WIRE=fp32` selects FP32); `ce`/`q8ce`/`internal` are refused on a mixed
set because their kernels do not exist for a foreign architecture.  A mixed-arch lossy 8-bit wire would need its
own implementation (the `q8ce` Hadamard/`q8_0` wire lives in the hosting library's copy-engine path) and a
cost-record gate, or an explicit decision to keep the mixed path exact-only.

**Next action.**  Decide whether to prototype/measure a q8 wire for `mixedce` (and/or the `multi-ar` module) against
the mixed FP32/bf16 arms with a cost-record gate (KLD + pp2048 on a homogeneous oracle, since mixed greedy text is
not reproducible), or record the mixed-arch exact-only wire as an accepted limitation.  Until a decision, keep
`HIGH-SPEED.md` explicit that `GGML_CUDA_ALLREDUCE=q8ce` does not cover mixed-architecture splits
(documented there in the #492 correction).
**Assessment (2026-12-22, no mixed-architecture pair in the current build; WORKLOG.md 261222.017,
`benchmarks/2026-12-22-mixed-ar-wire-assessment.md`).**

* Fresh r593 sanity on 2x gfx1201 (`Qwen3.8-27B Q8_0`, `-sm tensor`, pp2048/tg64) with the documented
  homogeneous diagnostic `GGML_CUDA_AR_COMM_STREAM=1 GGML_CUDA_AR_MODULE=0`: mixedce bf16 2721.96 / 29.33 t/s
  and mixedce fp32 2367.14 / 29.32 t/s vs default chain 2749.12 / 36.17 t/s.  The bf16 wire is worth ~13 %
  prefill over fp32 and is decode-neutral; mixedce's decode gap is structural (per-rank public-API dispatches),
  not wire bytes.
* The `mixedce` fallback stages and sums each foreign rank through the public backend API: `ggml_cpy`
  f32↔bf16 and `ggml_add` bf16.  There is no generic q8_0/Hadamard add op shared by every backend, so a q8 wire
  cannot be implemented in `mixedce` itself without new cross-backend ops (out of the AMD-only scope).
* A q8 mixed wire is therefore module-only (`libggml-multi-ar.so`).  The q8ce kernels live in `ggml-cuda.cu`
  static device functions, while the module compiles `ggml/src/ggml-hip/multi-ar.cu` + `allreduce-hip.cu`; adding
  q8 requires moving/porting the kernels into the module source, extending/wire-selecting the module ABI
  (currently ABI 2 has no wire parameter), covering all three collective forms and q8's `ne % 32`/rank/size
  fallbacks, a cost-record gate, and mixed-pair validation.  None of that can be validated here now: the current
  build is gfx1201-only and the box has no usable mixed pair (the gfx1036 iGPU is not served by this build).
* q8 is lossy and opt-in even on homogeneous sets (`q8ce`); mixedce's shipped bf16 wire is already the same
  rounding class as the homogeneous bf16 wire (`0.000460` KLD vs fp32, comparable to `0.000474` for ce-bf16 vs
  fp32).  A mixed q8 wire would be an opt-in high-speed arm, not a default.
* Recommendation: keep the mixed-architecture path exact-wire (bf16 default, fp32 control) and record this as
  an accepted limitation rather than porting q8 kernels without mixed hardware to validate/cost-record them.
  **Future plan (maintainer, 2026-12-22):** at a later date the 7900 XTX (gfx1100) card will be moved back into
  the single-R9700 box, giving a real gfx1201 + gfx1100 mixed pair; the module-side q8 wire can then be developed
  and validated there (not now).  Re-entry: that mixed pair becomes available, a per-arch gfx1036/gfx1100/gfx1201
  pair plus module is built, or a validated contributor patch arrives with a cost record and gate.

**Re-entry:** any change to the mixed comm transport or its wire, or a reporter request for a lossy mixed-arch
arm.

**Record.**  `TODO.md` #495 (filed 2026-12-22 with maintainer approval; assessed and deferred 2026-12-22);
discussion #600 (#discussioncomment-20628333); `benchmarks/2026-12-22-mixed-ar-wire-assessment.md`;
`patches/0016` (mixed-architecture comm domain); `ENVIRONMENT.md` §6 / §46; `DIAGNOSTIC.md` §46; `WORKLOG.md`
261222.014 / 261222.017 / 261222.018.

---

### 496. extend the r621 RDNA3.5 MXFP4/k-quant/FFN-activation optimizations to RDNA3 and RDNA4

**What the row is.**  r621 delivered the first RDNA3.5-only pass of the NemoChonk/MXFP4 optimization sequence
(`WORKLOG.md` 261224.001; campaign guidance in `~/MXFP4.md` §8).  RDNA3_0 (`gfx1100`) and RDNA4
(`gfx1200`/`gfx1201`) did not get those paths: every new runtime gate is `GGML_CUDA_CC_IS_RDNA3_5`.  This item is
the follow-up sequence on those two arch families, **using the r621 work and its validation as guidance** — not a
blind relaxation of the gate, because the stock path each mechanism replaces is different per arch.

**What r621 established (carry these forward).**  (1) **Exact dense k-quant INT8-WMMA** — per-32 Q8_1 activation
cache (`DS4` for Q4_K/Q5_K, `D4` for Q6_K), Q4_K/Q5_K/Q6_K weights read natively, block 0006; admission must be
checked against the arch's OWN `ggml_cuda_should_use_mmq()` switch.  On RDNA3_5 Q4_K/Q5_K always use MMQ, while
Q6_K above 256 rows is routed to the higher-precision dequant + rocBLAS family; the per-32 INT8 arm is a **lossy
family switch** there (measured mean KLD 0.003378 / same-top-p 96.814 % on Q4_K_M at `-ub 2048`, below the 98 %
default-on floor), so r621 caps Q6_K at `T <= 256` and keeps stock rocBLAS above it.  On RDNA3_0 the stock Q6_K
MMQ cap is 128 (`GGML_CUDA_Q6K_MMQ=1` can raise it) and Q4_K/Q5_K are MMQ; on RDNA4 `ggml_cuda_should_use_mmq`
already routes dense Q4_K/Q6_K at `ne11 >= 1536` to the r483 hipBLASLt-BF16 arm (unless pinned/disabled), so
RDNA4's admission boundaries must be measured rather than copied from RDNA3_5.  (2) **Routed MXFP4 exact
INT8-WMMA** — WTYPE 2 in `mmb_routed_exact_gemm_kernel`, doubled-E2M1 LUT, per-32 E8M0 weight scales,
`mmb_routed_weight_ok`/`ggml_cuda_mmb_supported_mmid` accepting MXFP4 on RDNA3_5 only; RDNA4 currently has no
routed MMB path (`routed=0`), and its existing `mmq-moe-kq-f16.cu` exact k-quant/IQ routed kernels are
RDNA4-scoped, so decide whether routed MXFP4 belongs in `mmq-moe-kq-f16.cu` (RDNA4) or is deferred, and measure
`IQ4_NL/IQ4_XS` + MXFP4 on RDNA3_0 without assuming the RDNA3_5 threshold.  (3) **Fused FFN activation** —
`SCALE → TANH → SCALE → RELU → SQR` as one kernel (`ffn_act_f32` and the `mmb_ffn_act_q8_1` helper that also
emits the downstream matmul's per-32 Q8_1 cache and elides the F32 output when that matmul is its sole reader);
the matcher lives in block 0016 and the kernels in blocks 0006/0007.  On RDNA4 the existing decode-side
`ggml_cuda_ffn_act_q8_1_try_fuse` (MMVQ Q8_1, `GGML_CUDA_FFN_ACT_Q8_1`) is separate — do not double-fuse or
change its default; on RDNA3_0/RDNA4 the fusion needs the RDNA4 WMMA fragment (`MMB_I8_FRAG_OFFSET(hi)=8*hi`,
`MMB_I8_ACC_M(e,hi)=8*hi+e`) and RDNA3_0's 8-byte fragment path validated before any default flip.  (4)
**Gate lessons**: pin `MOE_EXPERT_HEATMAP=load` on MoE arms; a same-process/arm KLD check on a MoE point can have
a ~1e-5 mean-KLD quantisation floor (`-0.000012` observed between identical arms on NemoChonk, absent on the
9B dense point where the gate reads `0.000000 / 100.000 %`); judge exactness where the stock kernel is the same
family (e.g. `-ub 256` Q6_K vs stock MMQ) and judge a rocBLAS/hipBLASLt replacement as a family switch with a
same-kernel control and the §46 rules, not by text alone.

**Next action (ordered).**
1. Baseline each arch: run `scripts/gate-prefill-logits.sh --ab` on the same dense k-quant/MXFP4 shapes against
   each arch's stock path first, with a clean probe of `ggml_cuda_should_use_mmq()` at the test ubatch.  If the
   stock kernel is MMQ, an exact arm is admissible; if it is rocBLAS/hipBLASLt, classify it as family-switch,
   cap it to the MMQ domain (as r621 did for Q6_K), or leave the replacement opt-in with a cost record.
2. Port the dense k-quant kernel admission (probably `GGML_CUDA_CC_IS_RDNA3_0` + `RDNA4`; keep `GGML_CUDA_MMB_KQUANT_I8`
   and `_MIN_T` as the existing knobs) and test `test-backend-ops -o MUL_MAT` for Q4_K/Q5_K/Q6_K on gfx1100 and
   gfx1201/1200; check the RDNA4 fragment shim and any VGPR/scratch spill before enabling.
3. Port the routed MXFP4 exact kernel/predicates on the arch whose routed MMB path actually runs; respect
   RDNA4's `routed=0` default and check `mmq-moe-kq-f16` ownership before touching it.
4. Port the FFN activation fusion matcher/helper on RDNA3_0/RDNA4 after checking the existing RDNA4 decode fuse
   and the MMVQ/Q8_1 cache readers; validate default == all-kill-switches text and the FFN Q8_1 cache path.
5. For each arch run the release ladder on that arch's box (build/whole-set, `validate-set.sh`, prefill-logit
   exact/family point, `test-backend-ops -o MUL_MAT`/`MUL_MAT_ID`, coherence/greedy hashes with pins,
   `check-shlib-symbols.sh`, `check-gen-docs.sh` if options change) before flipping any default on; update
   `scripts/numeric-defaults.tsv` with exact vs family-switch rows and record in `WORKLOG.md`/`INVARIANTS.md`.
   Carry the later MXFP4.md §8 items (GDN chunked BF16 tuning, GDN qkv concat/pad_f32, HC read/write/norm
   fusions, RDNA4 NemoChonk folds) in the same sequence after the k-quant/activation layers are settled.

**Re-entry:** an RDNA3_0 or RDNA4 box (gfx1100/gfx1200/gfx1201) is available for a validation arm, or a contributor
submits an arch-scoped patch with that arch's own baseline + KLD/text/gate evidence.  No new delivery block is
needed or authorized by this item: fold each arch's changes into the existing layer blocks (`0006`/`0007`/`0012`/
`0016`) unless the maintainer decides otherwise.

**Record.**  `TODO.md` #496 (filed on the maintainer's request 2026-12-24); r621 record `WORKLOG.md` 261224.001;
`~/MXFP4.md` §8 and §11; `patches/README.md` 261224.001; `INVARIANTS.md` r621.

---

### 498. Pre-existing gemma4 prune `copy_mask` null-buffer abort in `test-llama-archs`

**What the row is.**  `test-llama-archs -a gemma4` (and the default `test-llama-archs` run, first at the gemma4
fixture) aborts at `src/models/gemma4.cpp:654` in `llm_graph_input_gemma4_prune::set_input`:
`GGML_ASSERT(full->buffer && ggml_backend_buffer_is_host(full->buffer))`.  `copy_mask` guards `out->buffer` but
not `full->buffer`; the delivery's derived-kq-mask path can leave the packed mask unallocated when nothing else
consumes it.  This is the exact re-entry condition of closed `TODO` #384 / `INVARIANTS.md` r485 item 4 (the r365
co-batched Gemma4 shape no longer reproduced, but the null-buffer state does exist on this synthetic fixture).
`LLAMA_KQ_MASK_DERIVED=0 ./build-rocm/bin/test-llama-archs -a gemma4` passes **10/10** on the HOP-10 tree,
confirming the mechanism.

**Why it is not the known 3-GPU crash.**  This is a CPU/fixture graph path (`test-llama-archs`, default CPU
backend) and is a `full->buffer == nullptr` host-mask assert in an upstream-owned model file; it is not a
3-GPU/multi-device split crash.  It has been reached in every hop of the rebase campaign, including HOP-0/r628.

**Next action (requires a decision).**  Choose between: (a) guard `full->buffer` in `gemma4.cpp`'s `copy_mask` like
upstream's `llm_graph_input_attn_kv_unified::set_input` (touches an upstream-owned/unowned file -> new re-base
surface), (b) make the delivery's derived-kq-mask path allocate/keep the packed mask when gemma4's prune reader
needs it, or (c) restrict the derived path for this shape (e.g. a named predicate/hook rather than changing the
default).  Add the selected fix plus a `test-llama-archs -a gemma4` arm (and, if default changes, a KLD/text check
per the usual prefill rule).

**Re-entry:** every release's `test-llama-archs` run currently stops at gemma4; fix only with maintainer approval
because `src/models/gemma4.cpp` is outside the delivery's owned block files (`INVARIANTS.md` r485 item 4).

**Record.**  `TODO.md` #498 (filed on the maintainer's request 2026-12-24); `WORKLOG.md` 261224.026;
`INVARIANTS.md` r485 item 4; closed `TODO` #384 (`archive/worklog/WORKLOG-20261211.md`).

---

### 499. Validate `gate-uma-experts.sh` on `halo` (gfx1151 APU) for the HOP-10/loader-prefetch change

**What the row is.**  HOP-10 `38eff1303` skips startup mmap prefetch when MoE routed experts are host-resident
(`has_host_exps` over host-buffer `exps.weight` tensors in `src/llama-model.cpp`).  On local gfx1201 (discrete)
the applicable gates passed (`gate-host-pool.sh` 60/60, `gate-host-read-transport.sh` 30/30), but
`gate-uma-experts.sh` is the APU GTT-store gate and its header says the discrete host pool is unreachable there.
`halo` is a gfx1151 APU and is the correct validation box for the APU/GTT-store interaction with the new prefetch
predicate.

**Next action.**  On `halo` at the HOP-10 or final re-cut tree, run `gate-uma-experts.sh` with its required models
(its default `MODEL` exists; the default `MODEL_LAZY` path is absent there — point `MODEL_LAZY` at the available
Qwen4-35B-A3B UD-Q4_K_M shard or supply the expected file; `--quick`/`--no-ram` exist for a short pass, though the
release claim should use the full gate).  Record the PASS against the final tree with `scripts/gate-evidence.sh`.
If `38eff1303`'s prefetch skip changes any GTT-store behavior on the APU, fix in a follow-up with `gate-host-pool.sh`
and `gate-prefill-logits.sh` as appropriate.

**Re-entry:** an APU validation window on `halo` (`gfx1151`).

**Record.**  `TODO.md` #499 (filed on the maintainer's request 2026-12-24); `WORKLOG.md` 261224.026;
`wip/upstream-rebase-261224/LEDGER.md` HOP-10; `scripts/gate-uma-experts.sh` header.

---

### 500. Validate new server `pool_groups` / `pool_unit` embeddings API

**What the row is.**  HOP-10 `aa23e8815` added the server embeddings pool span API (`pool_groups`, `pool_unit`,
`tokens_byte_offsets`, `parse_pool_groups`, `LLAMA_MAX_POOL_SPANS`, `task.pool` span/groups, new
`tools/server/tests/unit/test_embedding.py`).  It auto-merged with the delivery `n_embd_out_impl` row-width
contract and server admission/parking kept (`gate-embeddings.sh` 4/4, `test-server-component` 83/587/0,
`gate-kv-admit.sh` PASS, `gate-park-idle-slots.sh` PASS), but the new Python unit test / `pool_groups` HTTP path
itself was not run in the HOP-10 ladder.

**Next action.**  Run `tools/server/tests/unit/test_embedding.py` (with the server test harness / build path) or a
targeted `/embedding` request exercising `pool_groups` with `token` and `byte` units, mean/cls/last pooling, the
64-span cap and an invalid-range 400 on the final re-cut tree; record the result as evidence.  No delivery code
change is expected unless the test exposes an interaction with the row-width or admission paths.

**Re-entry:** final re-cut test run / any server embedding change.

**Record.**  `TODO.md` #500 (filed on the maintainer's request 2026-12-24); `WORKLOG.md` 261224.026;
`wip/upstream-rebase-261224/LEDGER.md` HOP-10.

---

### 501. Linux-side validation of the CPU-miss MoE expert pool before default-on promotion (PR #657 follow-up)

**What the row is.**  PR #657 (`@zhq445078388`) landed the CPU-miss MoE pool hardening in release
`v20-9c6a37dab-r648` (tree `508e9488310edcfae0b9c97e51d5e534a04b7bef`, derived tip `a2d3e5a0d`, blocks
`0001`/`0012`/`0016`); `MOE_CPU_MISS_POOL` remains **opt-in, default OFF**.  The remaining work before a
default-on promotion is split between the Linux-side validation we run here and the Windows-side
re-validation the submitter runs on their 2x R9700; the split is recorded on PR #657
(https://github.com/stew675/llama-cpp-rdna-boosts/pull/657#issuecomment-8095716005) and in
`wip/moe-cpu-overlap/README.md` -> "Before promoting to default on (remaining after r648)".  This handle
tracks **our Linux side**; the submitter's Windows arms are tracked by them and should be combined here
before the default flip.

**Our Linux-side scope (gfx1201 + gfx1100, gfx1151 APU dormant check).**
1. 128K and 32K long-horizon coherence with `MOE_CPU_MISS_POOL=auto` on host-expert MoE shapes (`-ncmoe`,
   `q8_0` KV): coherent output / no garble, `gpu_timeouts=0`, `gpu_overflows=0`, healthy
   `gpu_fallbacks=0`, and the `-lv 4` census (`graph_invalidations`, `l2_fence_fallbacks`).
2. Full gate 87 and release ladder (current r648 tree and the default-on candidate tree):
   `test-moe-cpu-pool` + `--falsify`, 3-arch compile, `gate-host-pool.sh`,
   `gate-moe-devremap-partial.sh`, `gate-moe-promise.sh`, `gate-moe-residency-repro.sh --quick`,
   `gate-mwr-exact.sh`, `gate-prefill-logits.sh` (canonical and default-on reaching point),
   `check-offline-tests.sh`, `check-shlib-symbols.sh`, `check-gen-docs.sh`.
3. Two-slot acceptance purity and server concurrency on Linux: `llama-server -np 4` and sequential
   two-slot arms (one slot parked/prefilled while the other decodes), 1 GPU and 2+ GPUs; use the
   sequential two-slot arm as the text oracle and never a co-batched two-slot text diff
   (`GREEDY-PURITY.md` §38/§82).
4. Full `-sm layer` / `-sm tensor` acceptance matrix at 1, 2 and 3 devices, short (~256-token) and long
   decode; specifically measure the 2x `-sm tensor` 256-token short-run probe amortization the submitter
   reported at -10.8 % and decide whether default-on needs a short-run guard or the current warmup/backoff
   is acceptable.
5. MTP / speculative acceptance parity with `MOE_CPU_MISS_POOL=auto`: draft acceptance counts/mean length
   and exact output parity versus `MOE_CPU_MISS_POOL=0` on embedded-MTP and sidecar-MTP shapes at 1 and
   2+ devices.
6. Prefill-side role: long-prompt CPU pool measurements with default-on, whether prefill delegation needs
   its own cap/policy, and confirmation of no prefill-logit regression on the default-on path.
7. Default-on policy and records once the combined Linux/Windows results are green: flip the default in
   `moe_cpu_pool_parse_config()`, extend gate 87 for the default-on contract (unset arms/runs,
   `MOE_CPU_MISS_POOL=0` remains the inert kill switch), add the default-on
   `scripts/numeric-defaults.tsv` row and update `GREEDY-PURITY.md` §130 / `ENVIRONMENT.md` /
   `DIAGNOSTIC.md` §69, then get the maintainer's default-on decision and cut the release.
   The Windows-side counterpart (re-validation of 4/4 fault-injection 0-ULP, 32K coherence, `IQ3_S` MTP
   parity, `-np 4`, `-sm layer`/`-sm tensor`, MSVC host tests, Windows long-horizon/two-slot checks and
   `GGML_CUDA_SLAB=1` if available) stays with the submitter.

**Next action.**  Run the Linux matrix and gate list on the current r648 tree / a default-on candidate
tree as agreed on the PR, post the commands, hashes/census and faults to PR #657, and combine them with
the submitter's Windows results before the default-on decision.  No default flip until both sides are
green on the same tree and the maintainer signs off.

**Re-entry:** a Linux validation window on gfx1201/gfx1100 (and gfx1151 dormant check), the submitter's
Windows results on the same tree, or any code change suggested by the matrix.

**Record.**  `TODO.md` #501 (filed on the maintainer's request 2026-12-26); `WORKLOG.md` 261226.004,
261226.005, 261226.006; `wip/moe-cpu-overlap/README.md`; `INVARIANTS.md` r648;
`benchmarks/2026-12-26-pr657-moe-cpu-overlap-hardening.md`; PR #657 follow-up comment
https://github.com/stew675/llama-cpp-rdna-boosts/pull/657#issuecomment-8095716005.

---

---

## Accepted limitations (deliberately not fixed — do not re-report)

These are closed or accepted: no work is owed, and no row above tracks them (see *How this file is
organised*).  A handle is kept in the heading where one was ever allocated, so the dated records that cite
it still resolve and a re-entry condition has a name; the ones that never had a handle say `No handle`.

### #411 — (closed r401, amended r404) the four delivery-added FA pairs in the IMAGE's default

**r401** (the maintainer's ruling, 2026-12-01) cut `GGML_CUDA_FA_QUANTS`' default from nine pairs to upstream's
five (`q5_1` kept; `q4_0`, `q4_1`, `q5_0`, `iq4_nl` removed) for the image's size budget.  **r404 put the nine
back in the SOURCE default and left the five to the container** (`.devops/rdna-rocm.Dockerfile`'s
`FA_QUANTS_IMAGE`): the cut was a packaging decision, and as a source default it handed every q4_0/q4_1/q5_0/
iq4_nl user the f16-staging fallback -- measured **-22.4 % decode at d98304** and issue #412's report
(`INVARIANTS.md` r404, `CONTAINERS.md`).  Owner of the CMake line: block `0000`; the instances and the dispatch:
block `0004`.  Nothing is owed.

**Not taken, and not owed: the emitted-file prune the row also proposed** (31 of 81 `V <= K` pairs, 1987 -> ~837
instance files, ~1150 deletions, patch set 2154 -> ~1000).  It is a packaging / re-base-surface win with **no
build-time effect** (the default build never compiled the 72 mixed pairs), so it is not a release blocker.  If it
is ever wanted, re-issue it as a new handle and it needs three coordinated edits -- a bits-per-weight filter in
`generate_cu_files.py` (the `iq4_nl`/`q4_0` 4.5 tie keeps both directions), the `all` branch of
`ggml_cuda_fattn_instances()` in `ggml/cmake/common.cmake` (it `FATAL_ERROR`s when a listed combination has no
TU), and `patches/FILE-SET-RETIREMENTS.tsv` rows for the dropped names -- then the re-cut with
`check-rung-file-sets.py`, a default-`GGML_CUDA_FA_QUANTS` build and one `=all` build.  **Re-entry:** a build-time
reason for the prune appears, or an upstream re-base wants the file surface smaller.

### #282 — the mid-run latch's MIXTURE is a ~1e-5 path difference, and it is gated on the LOGITS (retired r299)

`MOE_HOST_POOL_PIN_FAULT=late` leaves a run with the pools it built before the refusal serving and the rest of the
tier stood down, so some ops take the cache path and the rest the scheduler's.  That mixture is a different fp32
association order, and it flips one near-tie token in a 32-token greedy run on some layouts -- **not wrong bytes**:
measured under the field-shape latch **mean KLD 0.000001 / max 0.000051 / same-top-p 100.000 %** (limits
0.005 / 98 %), while the wholesale arms stay byte-identical to `ref` on every build.  Nothing is owed: the
byte-identical *text* assertion was simply the wrong instrument for a mixed state, so `gate-host-pool.sh` now gates
`pinlate` on the KLD (base recorded in-run from the `ref` config) and keeps the text assertion for the wholesale
arms.  The arm itself was also repaired -- sizing moved to registration, so its `g_sized`-only latch had degenerated
to 1 pool of 141 and 2 served ops, and `late` now waits for the first routed op.  **Re-entry:** a mixture whose KLD
leaves 0.005 / 98 %, or one that produces a wrong answer rather than a different near-tie.  Record:
[`benchmarks/2026-11-16-pinlate-mixture-logits.md`](benchmarks/2026-11-16-pinlate-mixture-logits.md), `WORKLOG.md`
261116.006, `INVARIANTS.md` r299, `GREEDY-PURITY.md` §95.

### #141 — the eager take-over's bound is a CAPPED ARENA x a sub-complement pool (retired r274)

`moe_cache_update_host` declines the whole routed op when a pool-backed table is neither a pinned master
(`table_cold_ok`) nor covered by its pool (`pool_covers_table`) and the arena holds fewer than `n_used * n_tok`
slots.  Measured on r273 (2 devices, 35B-A3B Q4_K_M `-ncmoe 40 -lme 8` = 43.8 % coverage):
`MOE_EXPERT_CACHE_MIB=2048` (53 slots/table) reads **46.1 tg** at `-npl 8` against **102.8** for the cache being
off; `2560` (67 slots) fixes `-npl 8` (**134.2**) but not `-npl 16` (**66.2** vs 149.0 off), and the band top needs
**5120** (134 slots, **289.9**).  The row's own premise was wrong: the sub-complement host budget alone does not
reach the band — at the **default** arena the same `-lme 8` arm is the fastest measured (**298.7 / 384.0**, `0`
declines), because auto sizing clamps each table at `n_experts` (256 here).  Both knobs are needed at once, i.e.
asking too much of too little.

**The answers, in order** (cheaper than a cold-source redesign, and why nothing is owed): `MOE_EXPERT_CACHE_MIB=0`
is 2.2x faster than the declining arm; or `-lme auto` (the covering mirror) / `--host-experts pinned` (exempt by
construction); or recover the capped VRAM with block 14's streaming KV (`--kv-window`, `--kv-attendance-pool`).
Not shipped on purpose: a WARN for the cell (a code change and a gate for a configuration the delivery does not
validate, when `decline_all`/`takeover=` already name it at `-lv 4`).

**Re-entry condition:** a real operator report on a supported configuration, or a campaign that lowers the band's
need on its own merits (a legal cold source for a neither-tier expert — the `#273`/gather side of the same
population).  Record: [`benchmarks/2026-11-12-eager-takeover-arena-bound.md`](benchmarks/2026-11-12-eager-takeover-arena-bound.md);
`WORKLOG.md` 261112.010; `ENVIRONMENT.md` (`MOE_EXPERT_CACHE_MIB`); `INVARIANTS.md` r274.

### #319 / #320 / #321 — the APU store's refusal band, the drafter's head budget, and "the MTP draft is not reproducible" (retired r284)

**#319 (the lock policy's refusal).**  The band it named -- a clamp that covers the RAM shortfall but not one slot
per expert table -- turns out to be **unreachable for any model more than one slot-set over RAM**, and the real
tier minimum is `max(one slot per expert table, the cache's own floor)`; the loader tested the first alone, so a
clamp in between let the arena decline and then reported *"the arena is unavailable on this device"*.  The loader
now asks the backend for the floor (`ggml_backend_dev_gtt_store_arena_min`) and refuses with the number to raise;
the four measured arms on `halo` (refusal at `-lme 1`, refusal under a 1 GiB clamp, and `-lme 3` **running**) are in
`INVARIANTS.md` r284.  Refusing inside the band is **necessary**, and an operator whose clamp is below it has two
documented escapes (raise `ulimit -l`, or `MOE_EXPERT_GTT_MLOCK=0`, which bypasses the lock policy so the arena is
reclaimable rather than reserved).  Nothing is owed.

**#320 (sizing the store for a separate drafter's head).**  Parked by the maintainer (r263) and **retired
unimplemented**: the head is pinned *outside* the `-lme` budget on purpose, its bytes are metadata overhead read on
every draft step, so a store sized to include it would trade that away; making it budget-visible is a `common`/
`--fit` term with no measurement behind it and nothing depending on it.  No course of action, so no item.

**#321 ("an MTP draft over 2 devices is not reproducible").**  The attribution was wrong: it is **not** the draft
path and not a race.  A run's greedy text depends on the **expert cache's residency**, i.e. on the persisted
`.moe-heatmap` prior: with the drafter model *loaded* (not used) on a 2-device `-sm layer` split, one prior state
gives `7ca535e1da91` and another `7a3474cbe5f1`, each reproducible within its own state, and
`MOE_EXPERT_PREFILL_IN_PLACE=0` collapses the two (the r258/r266 in-place arm serves a fully resident table from the
arena and stands its fusions down, so residency selects the kernel set).  The consequence is a *comparison* rule, not
a driver fix: a text comparison across processes pins the cache state, exactly as it pins
`ROCBLAS_USE_HIPBLASLT=0`.  `scripts/gate-kv-residency.sh` now forces `MOE_EXPERT_HEATMAP=load` and its multi-device
section is green on the same assertions (`b08d3dbcb1e9` x3, per-device counters intact).  **Still open on the record,
and deliberately not an item:** the two arms are documented as reading the same bytes, so their *magnitude* is
unmeasured (`llama-perplexity` cannot load a drafter, which is the state that produces the partial residency);
re-entry is a prefill-logit arm that can, and a measurement above the 0.005 tolerance.  The chosen way to remove the
coupling -- teach the prefill fusions the in-place contract -- was implemented in r297 and **refuted**: those
fusions cannot fire for a cache-managed table at all, so the coupling was never theirs (`INVARIANTS.md` r297).
**CLOSED r298:** what r297 then blamed -- the in-place prefill *read* (`TODO` #335, #336) -- was a **stale alias**
resolving a sibling ROLE's arena, and the read itself measures KLD 0.000000 / top-p 100.000 % against the staged arm.
The comparison rule stands (pin the prior); the residency-to-text coupling it was written for does not.
Record: [`benchmarks/2026-11-16-in-place-read-alias-role.md`](benchmarks/2026-11-16-in-place-read-alias-role.md),
[`benchmarks/2026-11-14-residency-reproducibility.md`](benchmarks/2026-11-14-residency-reproducibility.md),
`INVARIANTS.md` r284 + r298, `GREEDY-PURITY.md` §89 (corrected) + §94.

### #300 — the attendance pool is NOT supported on a shared host/device pool (an APU) (retired r264)

The pool buys device memory back by keeping the authoritative KV in a **pinned host mirror**, so it only has a
meaning where the host and the device are **separate tiers**.  On an APU they are one: the KV is already in the
memory the GPU reads, there is nothing to buy back, and the two-tier resolve has no model to be correct against
(measured 2026-11-08: a *fully resident* pool still reported ~93 M byte mismatches against its own mirror, and each
run gave a different text).  The cache therefore refuses the request with **one** WARN and leaves the KV as it is;
the resident **window** (`--kv-window`) and the sparse decode arm *are* supported there and validated on gfx1151.
This is not a defect to re-report.  **Re-entry:** a *discrete* device, or a future tier whose mirror really is a
second memory pool.  Record: `WORKLOG.md` 261111.033, `INVARIANTS.md` r264, `scripts/gate-kv-residency.sh`.

### #275 — a prefill-dominated multi-slot mix (`-npl 4`, `-npl 8`) is slower with `MOE_HOST_POOL_RANK=decode` (r224)

The decode ranking is a **single-user** win and its sign inverts under `llama-batched-bench`'s prefill-dominated
mix: on the frozen real-world prior at `-lme 36`, `-npl 4` prefill is 1144.69 t/s against 1292.88 for `combined`
(**-11.5 %**), and one `-npl 8` rep measured -21 % in total (memory was not the cause: `MemAvailable` stayed at
40 GiB).  Accepted because a single-user stream is the common case, and the workaround is documented rather than
hidden: **`MOE_HOST_POOL_RANK=combined`** restores the pre-r224 ranking while keeping the demote, and that is the
setting for a deployment whose traffic is parallel slots.  The demote itself is safe in every cell measured
(+5.3 % single-stream, +1.8 / -0.9 / +0.3 % at npl 1/4/8).  Record: `WORKLOG.md` 261106.012 + the r224 entry,
`archive/work/host-expert-split/HANDOVER.md` §4.3, `ENVIRONMENT.md` (`MOE_HOST_POOL_RANK`).

### No handle — block 15's GTT tier does not reach a multi-device split, or Windows, or a discrete box

Three limits of the same tier, recorded together because they are one hardware story:

* **Multi-device is untested, not merely unclaimed.**  The per-device budget, the per-device head subtraction and
  the free-bytes query have never seen a `-sm tensor` / `-sm layer` split across APUs, and the prefill-stream hook
  declines by geometry on a slice (by construction, not by measurement).  Every box in this repo's validation set
  is one APU or discrete cards, so the gap cannot be closed here.  **Re-entry: a multi-APU host.**
* **Windows: the tier declines by design.**  The single-address premise does not hold on WDDM, so the run keeps
  the previous behaviour (one WARN).  Nothing forecloses an arm later — the platform part is one `mmap`+`register`
  function — and that is the re-entry.
* **The `llama-batched-bench -npl 1,4,8` width arm is NOT owed for this tier.**  It was owed for a discrete box,
  but the store/arena is **inert on a discrete GPU by measurement** (forced-on envs produce zero `GTT` lines:
  `plan_gtt_expert_store()` is only reached from the UMA branch, `gtt_store_open()` is never called, and
  `moe_cache_prefill_stream()` declines on `!g_gtt_arena`), so that arm cannot witness this tier there.  The width
  arm's own subject is decode width (blocks 12/14) and it lives in the MTP protocol, not here.  Record:
  `archive/work/apu-expert-gtt/MEASUREMENTS.md` §27.1 and §28.

### #343 — Q5_K / Q6_K / IQ4_XS `ssm_alpha` projections: closed r551 by the Q6_K requant gate PASS

**Accepted limitation (r304; CLOSED r551).**  The Q6_K requant `/llm/models/Qwen3.6/35B-A3B/Q6_K/Qwen3.6-35B-A3B-UD-Q6_K-requant.gguf` (all 60 `ssm_alpha`/`ssm_beta` tensors Q6_K) fired `gdn_epi: decode q6_K` / `verify q6_K` and passed the bit-identity arms at -ub 2/4/8/512; record `WORKLOG.md` 261217.023, `archive/work/todo-480-q6k-requant/`.  Historical text:  Block 10's GDN gate/beta epilogue takes `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` and
`MXFP4` (`mmvq_gdn_epi_type`), but neither this box nor the contributor's has a GDN GGUF whose
`ssm_alpha`/`ssm_beta` are `Q5_K`, `Q6_K` or `IQ4_XS`, so those three quant types run the same code path
*untested* by anything: the class survey in `DIAGNOSTIC.md` §7.1 covers Q8_0 (most files), F32 (the UD and
`Q6_K` files), `Q4_K` (lmstudio-community's 35B-A3B Q4_K_M) and `IQ4_NL` (which the epilogue declines by type,
so it is the reorder-only control).  What would close it: any GDN-architecture GGUF quantized by llama.cpp's own
`llama-quantize` from a UD-Q4_K_* source with `--token-embedding-type`/default rules (a `Q6_K` requant is the
cheapest), then `scripts/gate-gdn-epi.sh MODEL_Q=<that file>` — the gate's mechanism check is what would catch a
wrong `qk`/`vdr` in the ksplit body for that type (the arithmetic is the body's, shared with `Q4_K`, and the
per-row dot product is unchanged by construction).  Do not add a KLD arm for it before the mechanism line is
observed: an arm that never fires passes vacuously.  The same gap is recorded in the r304 release entry and in
the PR #322 reply, so it is a stated limitation, not a claim.

### No handle — a merged-layout (`hc_*_down_inject`) qwen4exp GGUF with Q8_0 hc weights is untested (r313)

**Accepted limitation** (r313, contributor PR #326).  Block 11's Q8_0 hyper-connection mixer covers the
**separate-tensor** UD layout (`hc_attn_down`/`hc_attn_up` Q8_0, inject F32 or Q8_0), which is what every UD file
on this box is and what `scripts/gate-hc-fusions.sh` and `test-backend-ops` were run against (`UD-Q4_K_XL`,
`test-backend-ops -o HC_COMBINE_MIX` 13/13 with the Q8_0 arms).  A **post-#31028 merged** file (`hc_*_down_inject`
as ONE tensor) takes the same kernels through two `ggml_view_2d` row views of the merged tensor, and the kernels
address every weight row packed at `ggml_row_size(ne[0])`, which a row view preserves -- so the path is
structurally identical to the separate-tensor one -- but **no such GGUF exists here or at the contributor's**, and
the synthetic merged-HC fixture (`tests/test-llama-archs.cpp`, the r303 arm) is F32 with `hc_lr 8`, so it never
reaches the fused op at all.  What would close it: any merged-layout UD flash-next GGUF whose hc weights are Q8_0
(`scripts/gate-hc-fusions.sh MODEL.gguf`, whose class line then says `FUSED-capable ... merged`, with
`SOFT_EXPECT=""`), or a fixture that can emit Q8_0 rows for the merged tensor and pass the fused gating
(`hc == 4`, `hc_lr == 320`).  `LLAMA_FUSED_HC_MIX=0` is the reference for anyone holding such a file; the same
gap is recorded in `archive/work/hc-mix-q8/README.md` and in the PR #326 reply, so it is a stated limitation, not
a claim.

### #404 — a biased FA op stages F16 by design (the native tile read is not exercised with the bias)

**Accepted limitation, not a defect** (r385 re-base, `A204`).  `ggml_cuda_fattn_tile_type_op()` pins an indexed-bias
op to the **F16-staged** tile pair, which is upstream's own configuration for a biased op: every biased shape reads
the CPU result (`FLASH_ATTN_EXT` 7666 OK / 0 FAIL), and every non-biased shape keeps the native q8_0/q4_0/bf16 read
untouched.  The combination that is *not* supported is native-read + bias, which measured NaN before the pin
(`hs=128 nh=2 gqa=3 kv=768 nb=7 n_stream=2 sinks=1`, exact-size K/V; `GGML_CUDA_FA_KV_NATIVE=0`, i.e. the f16 pair,
reads the CPU result).  No delivery model is an indexed-bias op, so the unmeasured win is only worth chasing if
Inkling-2-class models become a validated shape: then the work is the checked-form native row window plus a
`FLASH_ATTN_EXT -p "n_bins=[1-9]"` arm on the native pair.  `WORKLOG.md` 261130.031, the `A204`/`fixups` ledger rows.

### #393 — `draft-lilicorr` has no arm on this box: the type is now loadable, the driver is unexercised (r378)

**Accepted limitation** (r378 amendment, `WORKLOG.md` 261128.022).  `uses_dft()` now names `draft-dflash2` and
`draft-lilicorr` (block 09 amendment), so `--spec-type draft-lilicorr -md <head>` loads its drafter instead of being
ignored -- but there is **no LiliCorr head on this box**, so only the DFlash2 half of the fix has an arm
(`--spec-type draft-dflash2 -md Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf` -> `draft acceptance = 0.95833`, text equal to the
`-md`-alone auto-detect arm and to the plain no-drafter arm).  What would close it: any LiliCorr (or DFlash/DFlash2-with-
scorer) GGUF, then the same four-arm shape -- `--spec-type draft-lilicorr -md <head>`, `-md` alone, `--spec-type none
-md`, and no `-md` -- with identical greedy text on the first three and the `none` arm's one WRN; the drafting arm must
show a `draft acceptance` line and `DFlash target features`.  Nothing else is owed: the predicate is a list over
implementations that already shipped, and the delivery builds and validates with it.

### No handle — TQ1_0 / TQ2_0 (`MUL_MAT_ID`, draft decoding, a non-AVX2 CPU reference)

Block 17's `MUL_MAT_ID` is **not implemented**: a TQ (ternary) MoE keeps its expert tables on the CPU backend by
design, so such a model runs half on the GPU.  Draft/MTP decoding with a TQ model is untested (a speculator's TQ
weight would go through the same `MUL_MAT`, but no TQ model with an MTP head exists here), and the block's
bit-identity is stated against the **x86 AVX2** CPU path only — an ARM build accumulates in another order, so the
oracle itself does not exist there.  Re-entry: a TQ MoE GGUF (then `MUL_MAT_ID` is a feature, with the same
`gate-tq.sh` oracle extended to the routed form), a TQ model with a draft head, or an ARM box whose
`test-backend-ops` TQ run can be compared.  `scripts/gate-tq.sh` reports the first two as not covered rather than
skipping them silently, and `patches/README.md` block 17 names all three.

### #383 — the tool-text protection does not cover meaning-level injection or the realtime endpoint (r357, AMENDED r499)

**Accepted limitation** (r357, contributor PR #360; amended at r499 when `#382` shipped).  The protection keeps a
special-token string that arrives as CHARACTERS in a request body as text, across every input span of the rendered
prompt: a tool result, a tool call's arguments, an assistant's own content/reasoning, and -- since r499 -- `user` and
`system` text (the r357 role-scoped limit is gone; measured on gate 43, the forged turn in a `user` message keeps the
template's own 10 special tokens instead of 15).  What no tokenizer can stop, and this file records rather than tracks:

* **meaning-level injection.**  With the protection on, a forged "second tool result" is plain words inside the one real
  tool result, and the model can still choose to follow them (`archive/work/tool-text/`).  The defence is client-side:
  tool permissions, confirmation before side effects, least privilege.
* **`server-realtime.cpp`** builds its own chat session and never reaches `oaicompat_chat_params_parse()`.  Re-entry:
  that endpoint gaining a chat-template path of its own.

Two documented degradations remain, both narrow: a **request that carries media** takes the space fallback (the prompt
must stay a string for mtmd, which tokenizes it itself), so its tool data is broken with one inserted space
(`< |im_end|>`); and the legacy `--jinja`-off route renders its own prompt, marks nothing, and takes the same fallback.
A **non-BPE vocab is no longer degraded** (r499: the spans reach a `gemma4` vocab with the text byte-identical).  A
single-character protected string is unsplittable by either mechanism -- no vocab in fleet has one (checked with
`llama_vocab_get_attr`: Qwen3.8 0/33, Gemma4 0/24, a Llama-3 vocab 0/256).  Re-entry for the fallback: a client-side
escape on a media request, or mtmd taking a per-part tokenization.

Record: `patches/README.md` block `0016`, `MANIFESTS.md` gate 43, `DIAGNOSTIC.md` §26, `INVARIANTS.md` r499,
`archive/work/tool-text/`.
