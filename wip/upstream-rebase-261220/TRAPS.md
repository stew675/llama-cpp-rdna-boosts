# TRAPS — what has already been paid for

**Read this before the first carry.** Two sources:

* **§A — carried forward.** The authoritative trap list is
  [`archive/work/upstream-rebase-261206/TRAPS.md`](../../archive/work/upstream-rebase-261206/TRAPS.md) (T-1…T-78,
  itself carrying `archive/work/upstream-rebase-261130/TRAPS.md`), and the immediately preceding climb's
  [`archive/work/upstream-rebase-261216/TRAPS.md`](../../archive/work/upstream-rebase-261216/TRAPS.md) (which added
  T-80…T-88 for the `common.cuh` split, BF16, TQ, qwen4exp, MoE cache, server disk cache, draft buffer sharing,
  mixed K/V and Inkling). Everything there is binding; this section maps the ones this delta will meet.
* **§B — new, specific to the `c4b6890f8 → 18e1bd7e5` delta.** Measured 2026-12-20.

The rule: **a trap that has bitten twice is recorded here, not in a session's memory.**

---

## §A — the carried traps, mapped onto this delta

| trap | is | where it bites here |
|---|---|---|
| **T-1** upstream adds a row, the delivery keeps its own table | the archetype; bulk of the mechanical work | model/arch tables (`models.h`, `llama-arch.cpp`, `llama-model.cpp`), `common/arg.cpp`, `ggml.h` op enums, server tables |
| **T-2** a merge drops a whole *definition*, keeping its call sites | builds green by luck, or fails at link | `ggml-cuda-try-fuse.cu`, `mmq*.cu`, `fattn*.cuh`, `qwen4exp.cpp`, `tests/test-backend-ops/*` |
| **T-3** an auto-merged hunk is semantically wrong and the build cannot see it | **read every hunk in every file both sides touched**, even auto-merged | the 108 shared files; `34100709e` (14 shared warning fixes), `b8cf501a3` (31-file move), `0c93da0d7` (18 shared) |
| **T-4** signature drift is where the silent bugs live | param order, `bool`→`void`, `const void*` vs `const float*` | `77ea610b2` (NextN width), `b8cf501a3` (create_memory), `7e9975545` (batch_ext embeddings), `a537382b2` (server queue/sched) |
| **T-5** a half-resolved merge is the worst state to inherit | abort before staging; `reset --hard` after | every hop boundary — `PROCEDURE.md` §7.6 |
| **T-6** positional initialisers shift when a field is inserted mid-struct | append, always; re-read every positional init | `llama.h`, `ggml.h` op/subtype enums, `models.h`, model classes, `common_params` |
| **T-10** a gate can be VACUOUS and read green | the arm belongs to a later block, or another fusion owns the width | `gate-tq`, `gate-meta-slot`, `gate-ple-conv`, `gate-kv-admit`, server gates |
| **T-20** `-lv` is chosen by the arm | text/hash arms: no `-lv`; census: `-lv 4`; **`-lv 3` is the trap** | every arm |
| **T-21** pin `HIP_VISIBLE_DEVICES` | the iGPU is a HIP device | 3-GPU arms (`0,1,2`); the x8 pair (`0,2`) |
| **T-23** a fresh-process comparison needs `ROCBLAS_USE_HIPBLASLT=0` | that run only | every "is it the library?" question |
| **T-25** `test-backend-ops` modes: default=correctness, `perf`=timing, `support`=probes | a perf claim read from the default mode is not a measurement | MMQ/MMVQ/FA re-quants and tuning |
| **T-26** greedy text is a per-*device-count* reference on a tensor split | judge within one device count | every coherence arm at `-sm tensor` |
| **T-30** **a replacement is invisible to every gate** (the 8× FA loader) | the whole reason `preserve.py` exists | `b8cf501a3` (create_memory move), `ef5421c58` (test split), `775593b4b` (TQ), `0c93da0d7` (moe-cache-fit), `77ea610b2` (NextN width) |
| **T-32/T-33** BF16 K/V **and** BF16 arithmetic are both required; a BF16 `src1` reaching a `const float*` kernel computes garbage silently | — | Vulkan/Metal BF16 additions in this delta are out of scope, but shared `ggml.h`/`ggml.c` capability and any CUDA BF16 path are unioned, never narrowed |
| **T-42** **the snapshot is a moving target** | pin `18e1bd7e5`; re-check `git rev-parse origin/master` at the start of each session | every session start |
| **T-43** `preserve.py`'s `--after <upstream>` must be the **ladder position**, never `master`'s tip | — | every guard run |
| **T-44** `preserve.py` pairing can report **phantom** losses after a big upstream MOVE | — | `b8cf501a3` (create_memory), `ef5421c58` (test split) |
| **T-62** two MoE caches with one name | upstream `src/llama-moe-cache.cpp` vs delivery CUDA `moe-expert-cache.{cu,h}` | 3 upstream MoE-cache commits in this delta; see T-107 |
| **T-63** `qwen4exp.cpp` is touched by many delivery blocks | block `0010` owns the label; iface `0000`, loader `0012`; re-cut attribution | upstream 4 commits to `qwen4exp.cpp`; see T-108 |
| **T-70** the "all carried" check reads false if you diff ranges | use `hop.sh`'s `-x` trailer verification | every hop |
| **T-71** a hop that carries an upstream CUDA kernel change is text-blind | buy the changed kernel's op matrix + cross-arch text | `4e3b93a46`, `b06819177`, `2d69dd657`, `7b6f97fc5`, `8142a9c76`, `9eb67f8fe`, `fc811bad2`, `f863e4313`, `ca6e2e460`, `18e1bd7e5` |
| **T-72** `patch-id` and the T-3 multiset both lie if fed the wrong reference | left side = delivery set tip `fe15904dd`, not prev carry tip | every hop |
| **T-74** a resolution can drop delivery code in the same hunk that adds upstream's | per-line `grep -Fxq` check, account each missing line | every conflicted hunk |
| **T-75** the re-cut's conflicts are not the hop's conflicts | derive a file's rung by reverse-applying later blocks from the carry tree | HOP-7 and HOP-12 re-cuts |
| **T-76** `pkill -f build-llama-rocm` kills remote builds | `setsid nohup ssh … &`, poll logs | cross-arch arms (`fingon`, `halo`) |
| **T-77** a temporary block retirement needs four file-set rows; credit register breaks first | — | `0301` is already retired; verify only |
| **T-78** a reused scratch build dir carries stale libraries | gate 47 deletes `bin/*.so*` before building | optional gate / final re-cut |
| **T-80** `fusion.cu/.cuh` are deleted in the delivery; port matcher hunks into `ggml-cuda-try-fuse.*` | never resurrect the file | upstream touches it only through moe-cache/warnings in this delta |
| **T-81** header/instantiation moves are structural | take upstream's structure, re-home delivery additions, run `preserve.py` | `775593b4b` (TQ in `mmq-config-*.cuh`, `quantize-types.cuh`, `mmq-load-tiles.cuh`) |
| **T-82** BF16 is first-class | union, never narrow | shared BF16 capability + CUDA BF16 paths |
| **T-83** TQ family meets upstream | union, never renumber/replace delivery TQ | this delta adds upstream CUDA TQ support (`775593b4b`); see T-101 |
| **T-84** qwen4exp: delivery wins, measure additions | — | 4 upstream qwen4exp commits; see T-108 |
| **T-85** upstream MoE cache grew and must stay separate/dormant | — | 3 upstream commits incl. `--moe-cache-fit`; see T-107 |
| **T-86** server disk cache / sched union | delivery slot-sched/admission/parking/reuse priority | `7de71dc21`, `a537382b2`, `bc90d5510`, `3e3b48794`, `075e6c75d`; see T-104/T-105 |
| **T-87** draft compute-buffer sharing | delivery r563 Meta decline + kill switch | `c000059b9`; see T-106 |
| **T-88** mixed K/V dispatch | — | `2d69dd657` touches DKQ=576 FA dispatch; keep `gate-mixed-kv` reachable |

---

## §B — new traps, specific to this delta

### T-100 · Upstream deletes `tests/test-backend-ops.cpp` and splits it into one file per op group

Commit `ef5421c58` (HOP-7) removes the 19 517-line `tests/test-backend-ops.cpp` and creates
`tests/test-backend-ops/{attention,conv,fusion,gemm,recurrent,other,common,main,example}.cpp` plus `common.h`.
The delivery adds to the old file in blocks `0000`, `0004`, `0006`:

* `0000`: `ggml-ext.h`/`ggml-hc.h`/`ggml-qsa.h` includes, the `LLAMA_TEST_SEED`, `LLAMA_TEST_OP_NMSE` and
  `GDN_DBG_SAVE`/`GDN_DBG_DUMP` harness hooks, and the `test_hc_mix` / new-op test structs;
* `0004`: the q8_0/q4_0 K/V attention cases (packed/derived masks, partial query blocks, KV > one merged part);
* `0006`: the MMB dense/routed `MUL_MAT` / `MUL_MAT_ID` / `mul_mat_fusion` cases.

A cherry-pick stops on **modify/delete**. Never resurrect the old `.cpp` and never drop a delivery test case.
Port every delivery test/hook to the correct new group file (`common.cpp`/`common.h` for the shared harness,
`fusion.cpp` for whole-graph fusion tests, `attention.cpp` for FA, `gemm.cpp` for MUL_MAT/MMB, `other.cpp` for
the rest), and follow upstream's new `tests/CMakeLists.txt`. Run the T-74 per-line check against the delivery's
old `+` lines **after** the split.

### T-101 · Upstream adds TQ1_0/TQ2_0 CUDA support beside delivery block `0009`

`775593b4b` (HOP-7) adds 589 lines across 19 files: `ggml-common.h`, `convert.cu`, `dequantize.cuh`,
`getrows.cu`, `ggml-cuda.cu`, `mmq-config-*.cuh`, `mmq-load-tiles.cuh`, `mmq.cu/.cuh`, `mmvq.cu`,
`quantize-types.cuh`, `quantize.cu`, `mmq-instance-tq1_0/tq2_0.cu`, `vecdotq.cuh`. Delivery block `0009` is
whole-cloth contributor PR #358 with its own kernels, authorship trailer and `gate-tq.sh` (NMSE must read
exactly 0, three-arm text identity, census non-vacuity, non-TQ neutrality). Do not renumber/replace the
delivery's TQ types/predicates/instances, and do not let upstream's `supports_op`/instance table narrow a
delivery TQ arm. Classify each hunk: if upstream's support is an additional path keep both with a census;
if it competes for the same dispatch, that is **D401 — stop and ask**. Run `gate-tq.sh` and the op matrix.

### T-102 · `create_memory` moves into the model classes (31 files)

`b8cf501a3` (HOP-8) removes ~763 lines from `src/llama-model.cpp` and adds per-model `create_memory()`
overrides across every `src/models/*.cpp` + `models.h` + `llama-model.h`. The delivery owns model-loader /
graph-context hooks in `llama-model.*`, `models/*` and heavily rewrote `qwen4exp.cpp`. A large move is where a
semantic auto-merge silently loses a delivery hook (T-30). Read every hunk, re-home delivery hooks into the
moved method, and run `preserve.py` plus a model-load arm (`llama-cli -m … -n 1 --single-turn`, plus
`GGML_SCHED_DEBUG=2` if placement is involved).

### T-103 · NextN hidden-state width vs `n_embd_out` vs delivery `n_embd_out_impl`

`77ea610b2` (HOP-6) adds a separate NextN hidden-state width (`src/llama-hparams.*`, `llama-batch.*`,
`llama-context.*`, `llama-model.cpp`, `common/speculative.cpp`, `include/llama.h`, deepseek4/41, glm5-next,
qwen4exp, imatrix). The delivery carries `n_embd_out_impl` and the `gate-embeddings.sh` row-width contract
(r486). Keep both capabilities: add upstream's field/plumbing **without** renaming or narrowing the delivery's
`n_embd_out_impl` path, and re-read every positional initializer (T-6). Run `gate-embeddings.sh`.

### T-104 · Server unified-KV full preempt meets delivery KV admission/full-stop

`a537382b2` (HOP-8) adds `server-queue`/`server-slot-sched`/`server-context` logic to pause and recompute a
request when the unified KV cache is full, plus `common/arg.cpp` options and `tests/test-server-component.cpp`.
The delivery's block `0016` already owns `kv_admit_ok`/`kv_admit_cells`, `LLAMA_SERVER_KV_ADMIT[_RESERVE]`,
`LLAMA_SERVER_KV_FULL_STOP`, the victim rule, `n_batch_fill` and `take_deferred_tasks` (`gate-kv-admit.sh`).
Make **one scheduling union** with the delivery's admission/full-stop priority; never reduce the delivery's
cap/victim rule or delete a gate arm. Run `gate-kv-admit.sh` (including `--self-test`), the other server gates
and `test-server-component`.

### T-105 · Shared-prefix prompt across slots meets delivery slot-sched/parking

`7de71dc21` (HOP-5) changes shared-prefix handling across `server-context.cpp`, `server-slot-sched.*`,
`server-queue.*`, etc. (9 shared files). Delivery block `0016` owns parking (`LLAMA_SERVER_PARK_IDLE_SLOTS`),
reuse ordering and admission. Union with delivery priority, run `gate-park-idle-slots.sh`,
`gate-server-text-reuse.sh`, `gate-kv-admit.sh`, `gate-cache-ram.sh`, `gate-prefill-fairness.sh`/`duty`.

### T-106 · Compute-buffer sharing: upstream declines tensor splits, delivery declines Meta

`c000059b9` (HOP-7) returns no shared parent when either context is `LLAMA_SPLIT_MODE_TENSOR`. The delivery
already declines Meta sharing (r563, issue #562; `LLAMA_SHARE_COMPUTE_BUFFERS=0` used by `gate-meta-slot.sh`).
Union the predicates; do not let one bypass the other or drop the delivery kill-switch semantics. Verify with
`gate-meta-slot.sh` and the `graphs reused` census.

### T-107 · Upstream MoE cache grows and adds `--moe-cache-fit` (D402)

`4fd791031` (Gate/Up/Swiglu hunk), `0c93da0d7` (`--moe-cache-fit`, 18 shared files) and `000778bff` (in-graph
lookup after experts are pinned) belong to **upstream's host-side MoE cache**, a different engine from the
delivery's CUDA slab (`moe-expert-cache.{cu,h}`, block `0008`). Two engines stay two engines (D402, carried
from D202/D302): keep upstream's engine whole/separate/dormant, `--moe-cache-mib` default off, do not route
the delivery's expert access through it or let it move `-lme`/`--host-experts` placement. Union the CLI/help and
fit plumbing without changing delivery defaults; regenerate generated docs. Preserve the delivery's two
adaptations in `src/llama-moe-cache.cpp` (`llm_split_mode_is_tensor_like(...)` and the `GGML_OP_RESHAPE` `sel`
cross-check). Inspect `4fd791031` carefully: its hunk is in upstream's cache file, not the delivery fusion
dispatcher.

### T-108 · `qwen4exp` deep changes: delivery wins, measure genuine additions (D403)

Upstream commits: `858a5fe92` (PLE metadata overlapping-head-range validation — additive loader capability),
`77ea610b2` (NextN width, T-103), `b8cf501a3` (create_memory move, T-102), `79513e8fb` (attention output gate
on strided view, drop `cont` — measure op-level before adopting over the delivery graph). Default is the
delivery's `qwen4exp.cpp` graph (QSA derived visibility, PLE conv fold, hc fusions, DFlash layer-input taps,
MTP head). Adopt upstream only on measurement, keep both arms where unmeasurable, and run
`gate-qwen4exp-quant-coherence`, `gate-ple-conv`, `gate-qsa-multiseq-purity`, `gate-hc-fusions`,
`gate-meta-slot`.

### T-109 · MMQ load re-quants and band tuning meet delivery quantize dispatch/bands

`f863e4313` (q2_k -> q8_0 on load), `ca6e2e460` (Q3_K -> q8_0), `18e1bd7e5` (iq2_xs -> q8_0), `fc811bad2`
(few-row MMQ MXFP4) and `b06819177` (J=32 RDNA3 register spills) touch `mmq*.cu/.cuh`,
`quantize-types.cuh`, `mmq-load-tiles.cuh`, `mmq-config*.cuh` and `ggml-cuda.cu`. The delivery owns the
quantize dispatch API (block `0003`) and the MMQ/MMVQ band boundaries (`GREEDY-PURITY.md` §118,
`INVARIANTS.md` r419). Keep every band boundary; union the load-time re-quants with the delivery dispatch;
run `test-logits-width-probe RS=0`, `gate-prefill-logits.sh`, and the `MUL_MAT` op matrix per type.

### T-110 · FA dispatch/tuning changes meet delivery block `0004`

`2d69dd657` (tile kernel for DKQ=576 FA with separate V), `7b6f97fc5` / `d2413cefa` (indexed bias in FA MMA
f16, Turing+), `9eb67f8fe` (optimize sparse-tile masking, tune RDNA3/4 and CDNA1). Union with the delivery
tile/mma/band predicates and sparse/quantized K/V instances; never drop a delivery instance (guard
`preserve.py`). Run the FA op matrix (`test-backend-ops -o FLASH_ATTN_EXT`), and `gate-mixed-kv` where the
dispatch/instance list changes.

### T-111 · KV memory changes meet delivery streaming/growable KV

`0c4e8c850` (k-pool reserve by stream count in unified KV; `llama-context.*`, `llama-memory-hybrid-idx.*`) and
`8f3abefc7` (re-create KV cache when FA resolves disabled; `llama-context.*`) touch blocks `0012`/`0014`.
Union, then run `gate-kv-residency.sh`, `gate-park-idle-slots.sh`, `gate-kv-admit.sh`.

### T-112 · mtmd/vocab/model-loader additions

`7e9975545` (mtmd embeddings directly to `llama_batch_ext`, 14 shared files), `e9be3d8f6`/`15f00d216`
(mtmd reallocs), `b4db4ebf8` (Glimmer 1.5), `af0cdb0a1`/`518320e0f`/`9f7ebbcb9`/`517de4be6` (vocab changes),
`80ca635e13`/`3ea58b123`/`67c5ad3dd` (NemoChonk), `77aef257b` (Aion). Mostly additive model tables/loader/
vocab work; keep the delivery's block `0018` mtmd changes, the model loader hooks and vocab paths intact.
Watch T-1/T-6 and run `test-chat`, `test-tokenizer`, `test-llama-archs` where touched.

### T-113 · `common/arg.cpp` compile-time refactor + generated docs

`28c8a81a9` restructures `common/arg.cpp` for compile time; `0c93da0d7`, `a537382b2`, `bc90d5510` and others
add options. Every option addition/changes owes a regeneration of `tools/{cli,completion,server}/README.md`
(`scripts/check-gen-docs.sh`), folded into the last official block touching `arg.cpp`, never into `0300`.
Preserve every delivery option and its help text/handler.

### T-114 · HIP device-code compression lands then is reverted

`42d85ab2d` (HOP-6) enables embedded device-code compression by default and `5079a9723` (HOP-8) reverts it.
Carry both commits in order; do not "helpfully" drop either. If a hop boundary splits them, the intermediate
rung is allowed to have compression on (it is upstream's own sequence).

### T-115 · an upstream test can land before its own fix (HOP-1's `hsk=576` q8_0 separate-V FA case)

`83b768e2d` (HOP-1) added the quantized K/V FA matrix including
`FLASH_ATTN_EXT(hsk=576,hsv=512,nh=2,nr23=[8,1],kv=1024,nb=64,q8_0/q8_0,permute=[0,2,1,3],v_is_view_of_k=0)`,
which fails (`ERR ~1.9`) until upstream's own fix `2d69dd657` (HOP-3) makes the chooser use the tile kernel for
DKQ=576 with a separate V. A red per-hop gate caused by an upstream test/fix pair is **attributed, not ignored**:
carry the upstream fix forward as a `-x` tip fixup (`2d69dd657` was applied at HOP-1; HOP-3's `hop.sh` skips it
as already carried) and record the fixup in `LEDGER.md`. In `fattn.cu` keep the delivery's chooser rules and
add only the `K->ne[0] == 576 && !V_is_K_view` early return; in `fattn-tile.cu` the delivery deleted the two
quant predicate functions (`tile_can_use_quant` / `tile_shall_use_quant`), so upstream's non-HIP-only tweak
inside them is not taken (keep the deletion).
