# The survey — what the branch is, how it is built, and what it does not transfer

**This file is the reading, filed.** It exists so a later session does not have to re-read 65 commits to know what
the `ITEMS.md` register came from, and so the boundary between "we read this" and "we may use this" is written down.
**Nothing in this file is a source of code.** See `README.md` §0 for the rule and `README.md` §5 for the refusals.

Surveyed 2026-12-08 at `~/qwen4-decode/llama.cpp`, branch `qwen4-decode`, tip `eb30917a3`, 65 commits
`aa16847d7..eb30917a3`, one author (`Nipuna H Herath`). Treat the local checkout as a reading copy: it is not a
build we validate and it is not kept in sync with anything of ours.

## 1. What it is

An independent RDNA4 decode-optimisation branch on plain upstream `llama.cpp`, in two clusters:

| cluster | commits | what it touches |
|---|---|---|
| Inkling 2 (`inkling2:`, `CUDA/HIP: one kernel for …, fused …, pad mmvf, TANH+MUL, REL_BIAS`) | 36 | 6 new CUDA TUs (`attn-prep`, `ctrl-batch`, `ctrl-mix`, `depth-mix`, `situ`, `wo-conv`), `ssm-conv`, `rope`, `softcap`, `unary`, `mmvf`, `fusion`, `llama-graph`, `src/models/inkling2.cpp`, a new `GGML_OP_REL_BIAS` |
| qwen4exp / QSA / MoE / GDN (`CUDA/HIP: Qwen4 …`, `… RDNA4 mmvq …`, the alias fixes) | 29 | `dsv4-hc`, `mmvq` (+716 lines), `fattn-tile`/`fattn-mma-f16`/`fattn.cu`, `fusion`, `q8_1` cache in `common.cuh`, `tests/test-backend-ops.cpp` (+1779) |

Net diff against its own base: **43 files, +8348 / −278.** The boundary between the clusters is fuzzy (the mmvf grid
pad and the `TANH+MUL` unary are general), which is why the register's items are grouped by *our* concern and not by
theirs.

Its base is upstream `aa16847d7`; **our release base is 50 upstream commits behind that**. So the branch is not "our
tree plus 65 commits" — it is a different upstream with a different allocator, a different `fusion.cu` layout (upstream
consolidated the fusion code after our base; our tree carries `ggml-cuda-try-fuse.cu`), and a different graph builder
for the same models.

## 2. How it is built (the part worth copying, and the only part)

Per commit, essentially always:

1. the replaced node chain, in ops, with the launch count before and after;
2. an exactness claim **and its failure mode** — "bit-identical because the same lanes, the same order, the same
   sums", or "KLD 0.000000 at `-ub 1` and `-ub 3` against the fusion off", or a measured error against the CPU;
3. a `test-backend-ops` case at real shapes, added with the fusion;
4. a kill switch (`GGML_CUDA_*=0`) and, where the mechanism is text-invisible, a census line;
5. the box, the model file, the shape and the tok/s.

Two habits are worth naming because they are the reason this reading was worth the time:

* **Self-correction as its own commit.** Several commits exist only to record that a previous commit in the same
  series was wrong: a `small_k` extension reverted for multi-iteration rows with the per-shape µs that showed it, a
  `MUL_MAT_ID` alloc dep dropped because the upstream it was rebased onto changed the graph, a hot-fix that made the
  branch build for NVIDIA again. That is the same discipline as a `WORKLOG` entry that refutes an earlier one.
* **Whole-graph test cases per fusion.** 17 new `test_*` structs, each building the *unfused* pattern as a graph and
  comparing it to the CPU reference. This is the observation the delivery is thinnest on (we add 5), and it is the
  seed for `I1`.

## 3. What it claims, by mechanism (a reading index, not a licence)

Recorded so an item can say "the shape of this question is known"; **no numbers here are ours, and none may be
quoted as a result.**

**Launch-count reductions in a fixed graph.** Per-head attention prep of one token; a SITU activation as one
elementwise launch; loop controllers batched without the concat; the layer residual and the MoE weighted sum folded
into a one-token conv step; the RMS norm after a depth mix folded into the mix kernel; the attention-output
projection and its conv step as one launch; the one-token conv step with its state; `MUL(x,w) → L2_NORM → SCALE`;
`TANH + MUL` as a fused unary; consecutive F32 matvecs on one vector in one grid; the Qwen4 QSA k-pool write chain
as one launch; a Qwen4 hyper-connection mix (11 nodes) as two kernels; a shared expert run as an extra channel of the
routed-expert kernels; the GDN layer's five input kernels as two; the GDN gated norm writing the next matmul's q8_1
input.

**Dispatch and shape rules.** RDNA4 `mmvq` warp/row counts for 2..8 columns; `small_k` admitted on RDNA4 only where
one warp covers the row in one iteration; RDNA4 `mul_mat_vec_f` grids padded off a multiple of 256 blocks; an
`hc`-mix down kernel shaped by blocks-per-read at one token; sparse attention for head 256 on RDNA4 over the tile
and WMMA kernels with 2- and 4-query tiles.

**Precision / rounding.** hc-mix activations rounded *as* `quantize_q8_1` with int8 dot products — adopted there
because the f32 version measured **further** from a Q8_0 reference than the unfused path.

**Memory / graph.** `GGML_OP_REL_BIAS` as one op so a prompt batch's relative-position bias chain stops reserving
every link of the chain at full size; a whole-graph `REL_BIAS` CPU reference.

## 4. What we independently already have (the confirmation, not the lesson)

Measured or read in the delivery while surveying. These are **not** items: they are why several of its commits add
nothing here, and they are the reason to trust the rest of the reading.

| its mechanism | our state |
|---|---|
| a per-graph q8_1 copy cache reused across matmuls | we ship one (`q8_1_cache_get`, keyed on tensor + canonical row layout + stream, arena-backed, `GGML_CUDA_Q8_1_CACHE_EXACT` A/B) |
| `hc` mix in q8_1 rounding + dp4a | we ship exactly this (`hc-mix.cu` mirrors `quantize_q8_1`; `vec_dot_q8_0_q8_1_impl`). Its measurement is a useful third-party datum for block `0010`'s note: f32 activations read *worse* than the unfused path, q8_1-rounded reads better |
| `mul_mat_vec_f` grid pad at a multiple of 256 blocks | `ggml_cuda_grid_stall_pad` already covers that site with a **broader** trigger (`nblk % 256 == 0` or `nblk*nthr % 65536 == 0`) and a pad-possible check |
| RDNA4 `mmvq` shape rules / `small_k` region rule | we ship a far larger RDNA4 weight rule, decode grid and ksplit; its self-correction lands on the same rule as `GREEDY-PURITY.md` §118 |
| a depth-mix / loop-controller fusion | block `0011` ships three (contributor PR #429), independently designed |
| **sparse attention at head 256 on RDNA4** | we ship it, in a different form: the delivery's own QSA path (`qwen4exp_qsa_sparse`, default on, with the fused `INDEXER_SCORE`/`INDEXER_TOPK` kernels behind it) plus a **per-arch dense-decode crossover** (`qsa_dense_decode_until`). Its upstream arm is inert on RDNA for a reachability/purity reason only. So the *capability* is not the gap; the **crossover constant is stale** — it was measured 2026-09-07 and the gfx1151 half of it has already been revised once. That is item `I4` |
| per-arch gating of an unmeasured path | we validate more arches than it measured on, so its `RDNA4`-only gate is narrower than ours, not stricter |

## 5. What does not transfer (refusals, with the reason)

1. **Numerically moving fusions presented as wins.** Its first Inkling commit reads tok/s *and* KLD `0.0020` against
   its own previous build; the `-ub 512` depth-mix reshape reads mean KLD `0.0019`. Under the delivery's rule those
   are gated or declined, and this campaign does not start from them.
2. **A relaxed test tolerance** (1e-4 → 5e-4 on cases that gained a quantized matmul after them). Its reasoning is
   measured and honest on its own oracle; ours is equivalence to the unfused chain, so there is nothing to relax and
   nothing to inherit.
3. **A new ggml op without a capability gate.** Its `REL_BIAS` is implemented for CUDA/HIP and CPU only; any other
   backend silently schedules the node on the CPU. Our scope policy allows an AMD-only fix, not a *graph* that leaves
   a 512-token ubatch's bias on the CPU on Metal/Vulkan/SYCL. This is why `I5` prices an allocator-side alternative
   first.
4. **A runtime bug workaround taken as a design.** It stopped capturing multi-token HIP graphs to dodge a
   `hipGraphExecUpdate` fault inside `libamdhip64` on ROCm **7.2.4**. We run 10.2/10.1 and our design deliberately
   captures multi-token graphs; `I8` asks whether the fault class is reachable *here* and records the answer, and
   nothing else.
5. **Cross-model mechanisms carried by a name.** "Step 18", "the 9th expert" and its env-switch list are its own
   vocabulary for a graph its builder produces. Ours builds the same families differently (merged layouts, the
   movable slab, the hc quantize floor), so the mechanism has to be re-derived against our graph before it means
   anything — which is `I9` and `I10`'s job, and why both start with a census.

## 6. Housekeeping for a later session

* The checkout is a reading copy. It is not a source, it is not in `release.json`, and `scripts/apply-all.sh` must
  never be pointed at it.
* If it is ever fetched again, note that it force-pushes and that its `master` moves: a re-read must re-establishes
  the base delta (`git merge-base`, and the count against `release.json.base`) before any comparison is made.
* Do not paste its diff, its kernels or its commit messages into a record. A record keeps the *question* and our
  *answer*; `AGENTS.md` → *Editing the docs* also forbids quoting a maintainer's words, and the same restraint
  applies for a third party's code.
