# TRAPS — what has already been paid for

**Read this before the first carry.** Two sources:

* `archive/work/upstream-rebase-261206/TRAPS.md` (T-1…T-78) and
  `archive/work/upstream-rebase-261220/TRAPS.md` (which added T-100…T-110 for the previous delta).
  Everything there is binding; §A below maps the ones this delta will meet.
* `archive/work/upstream-rebase-261220/TRAPS.md` §A/B for the full text of every carried trap.
* §B is new and specific to the `6a72ead81 → 9c6a37dab` delta, measured 2026-12-24.

The rule: **a trap that has bitten twice is recorded here, not in a session's memory.**

---

## §A — the carried traps, mapped onto this delta

| trap | is | where it bites here |
|---|---|---|
| **T-1** upstream adds a row, the delivery keeps its own table | the archetype; bulk of the mechanical work | model/arch tables (`models.h`, `llama-arch.cpp`, `llama-model.cpp` — GLM-5.4, plamo2, HGGC), `common/arg.cpp`, `ggml.h` op/backend enums, server/backend tables |
| **T-2** a merge drops a whole *definition*, keeping its call sites | builds green by luck, or fails at link | `ggml-cuda-try-fuse.cu`, `mmq*.cu/.cuh`, `mmvq.cu`, `fattn*.cu/.cuh`, `gated_delta_net.*`, `inkling2.*`, `tests/test-backend-ops/*` |
| **T-3** an auto-merged hunk is semantically wrong and the build cannot see it | **read every hunk in every file both sides touched**, even auto-merged | 107 shared files; `20dfac565` (20 shared), `2cd6e67b0` (11), `cbe12fcef` (10), `29bf7a1b2` (10), `5f8595928` (11) |
| **T-4** signature drift is where the silent bugs live | param order, `bool`→`void`, `const void*` vs `const float*` | `20dfac565` (kv-offload-dir), `e251ff1fd` (mmvq src1 grouping), `2bd161d32` (hint injection), `cc69a1f76` (batch_ext) |
| **T-5** a half-resolved merge is the worst state to inherit | abort before staging; `reset --hard` after | every hop boundary — `PROCEDURE.md` §7.6 |
| **T-6** positional initialisers shift when a field is inserted mid-struct | append, always; re-read every positional init | `llama.h`, `ggml.h` enums, `models.h`, model classes, `common_params`, `llama_cparams` |
| **T-10** a gate can be VACUOUS and read green | the arm belongs to a later block, or another fusion owns the width | `gate-tq`, `gate-meta-slot`, `gate-ple-conv`, `gate-kv-admit`, server gates, `gate-inkling-decode` |
| **T-20** `-lv` is chosen by the arm | text/hash arms: no `-lv`; census: `-lv 4`; **`-lv 3` is the trap** | every arm |
| **T-21** pin `HIP_VISIBLE_DEVICES` | the iGPU is a HIP device | 3-GPU arms (`0,1,2`); the x8 pair (`0,2`) |
| **T-23** a fresh-process comparison needs `ROCBLAS_USE_HIPBLASLT=0` | that run only | every "is it the library?" question |
| **T-25** `test-backend-ops` modes: default=correctness, `perf`=timing, `support`=probes | a perf claim read from the default mode is not a measurement | MMQ/MMVQ/FA/argsort/softmax changes |
| **T-26** greedy text is a per-*device-count* reference on a tensor split | judge within one device count | every coherence arm at `-sm tensor` |
| **T-30** **a replacement is invisible to every gate** (the 8× FA loader) | the whole reason `preserve.py` exists | `20dfac565` (kv-offload), `2cd6e67b0` (MMQ layout), `e251ff1fd` (MMVQ src1), `cbe12fcef` (inkling), `cc69a1f76`/`aa23e8815` (embeddings) |
| **T-32/T-33** BF16 K/V **and** BF16 arithmetic are both required; a BF16 `src1` reaching a `const float*` kernel computes garbage silently | — | `127699c61` (BF16 GDN decode fusions), `d6b5810cc` (Vulkan BF16 matmul), `5c9cd370b` (UE4M3/F8_E4M3) |
| **T-42** **the snapshot is a moving target** | pin `9c6a37dab`; re-check `git rev-parse origin/master` at the start of each session | every session start |
| **T-43** `preserve.py`'s `--after <upstream>` must be the **ladder position**, never `master`'s tip | — | every guard run |
| **T-44** `preserve.py` pairing can report **phantom** losses after a big upstream MOVE | — | `20dfac565`, `29bf7a1b2`, `5f8595928` |
| **T-62** two MoE caches with one name | upstream `src/llama-moe-cache.cpp` vs delivery CUDA `moe-expert-cache.{cu,h}` | `cf11ccf42`, `3432cc9af` (both upstream cache — keep separate/dormant, D402) |
| **T-63** `qwen4exp.cpp` is touched by many delivery blocks | block `0010` owns the label; iface `0000`, loader `0012`; re-cut attribution | `20dfac565` touches it this delta; keep the delivery graph (D403) |
| **T-70** the "all carried" check reads false if you diff ranges | use `hop.sh`'s `-x` trailer verification | every hop |
| **T-71** a hop that carries an upstream CUDA kernel change is text-blind | buy the changed kernel's op matrix + cross-arch text | `223a76a1f`, `cbaade73f`, `2cd6e67b0`, `127699c61`, `e251ff1fd`, `cbe12fcef`, `5c9cd370b`, `532f04bf6`, `3829b077c`, `e4b54f391`, `6530e17ae` |
| **T-72** `patch-id` and the T-3 multiset both lie if fed the wrong reference | left side = delivery set tip `a2671bea9`, not prev carry tip | every hop |
| **T-74** a resolution can drop delivery code in the same hunk that adds upstream's | per-line `grep -Fxq` check, account each missing line | every conflicted hunk |
| **T-75** the re-cut's conflicts are not the hop's conflicts | derive a file's rung by reverse-applying later blocks from the carry tree | final re-cut (HOP-10) |
| **T-76** `pkill -f build-llama-rocm` kills remote builds | `setsid nohup ssh … &`, poll logs | cross-arch arms (`fingon`, `halo`) |
| **T-77** a temporary block retirement needs four file-set rows; credit register breaks first | — | `0301` stays retired; verify only |
| **T-78** a reused scratch build dir carries stale libraries | gate 47 deletes `bin/*.so*` before building | final re-cut |
| **T-80** `fusion.cu/.cuh` are deleted in the delivery; port matcher hunks into `ggml-cuda-try-fuse.*` | never resurrect the file | `cbaade73f`, `127699c61`, `e251ff1fd`, `fea8bb72b` all touch them — see T-200 |
| **T-81** header/instantiation moves are structural | take upstream's structure, re-home delivery additions, run `preserve.py` | `3829b077c` (FA ncols2 trim), `2cd6e67b0` (dp4a MMQ layout) |
| **T-82** BF16 is first-class | union, never narrow | `127699c61` (BF16 GDN decode fusions), `d6b5810cc` |
| **T-83** TQ family meets upstream | union, never renumber/replace delivery TQ | no new TQ commit in this delta; verify only |
| **T-84** qwen4exp: delivery wins, measure additions | — | `20dfac565` touches `qwen4exp.cpp` (kv-offload-dir); keep delivery graph, union loader/capability |
| **T-85** upstream MoE cache grew and must stay separate/dormant | — | `cf11ccf42`, `3432cc9af`, `d106dbe71`, `841b0c287`; keep delivery CUDA cache default |
| **T-86** server disk cache / sched union | delivery slot-sched/admission/parking/reuse priority | `8aa63a888`, `9fe57f753`, `2bd161d32`, `cc69a1f76`, `aa23e8815` |
| **T-87** draft compute-buffer sharing | delivery r563 Meta decline + kill switch | `726e634cf` (rotate meta compute views) — union with Meta slot/sharing rules |
| **T-88** mixed K/V dispatch | — | `3829b077c` (FA ncols2 trim) — keep delivery instances, `gate-mixed-kv` reachable |

---

## §B — new traps, specific to this delta

### T-200 · `fusion.cu` / `fusion.cuh` modify/delete again (4 commits)

Upstream modifies the delivery-deleted `ggml/src/ggml-cuda/fusion.cu` in `cbaade73f` (ssm_conv_state fusion),
`127699c61` (BF16 GDN decode fusions), `e251ff1fd` (MMVQ src1 grouping) and `fea8bb72b` (GLU in place), and
`fusion.cuh` in `e251ff1fd`.  Never resurrect either file.  Port each hunk by hand into
`ggml-cuda-try-fuse.cu/.cuh` or the owning kernel file, then `git rm` the conflicted path.  Check every
delivery matcher/fusion still exists via `preserve.py` and the owning `gate-*` (gdn-epi, glu-inplace,
lora-fusion, fusion-alias-copy).

### T-201 · `--kv-offload-dir` mapped-file sparse-attention K/V (20 shared files)

`20dfac565` touches `src/llama-context.cpp`, `llama-kv-cache.{cpp,h}`, `llama-memory-hybrid-idx.{cpp,h}`,
`llama-memory-hybrid.{cpp,h}`, `llama-memory.h`, `llama-model.cpp`, `models/{qwen4exp,nemochonk,dflash}.cpp`,
`models/models.h`, `common/common.{cpp,h}`, `common/speculative.cpp`, `common/arg.cpp`, `include/llama.h`,
`llama-graph.cpp`, `llama-graph.h`, `llama-ext.h`, `llama-cparams.h`, `src/llama-graph.cpp`,
`src/llama-kv-cache.cpp`, `src/llama-memory-hybrid-idx.cpp`, `src/llama-memory-hybrid.cpp`, `src/llama-memory.h`,
`src/llama-model.cpp`.  Delivery blocks `0012`/`0014` own streaming/growable KV, window/attendance, hybrid index
memory and the qwen4exp/nemochonk graphs.  Add the capability opt-in without narrowing delivery paths or
changing defaults; run `gate-kv-residency`, `gate-park-idle-slots`, `gate-meta-slot`, `gate-mixed-kv` and a
model-load arm.  Any competing allocation/residency decision is D501.

### T-202 · dp4a MMQ MMA data layout (11 shared files, HOP-4)

`2cd6e67b0` touches `mmq-load-tiles.cuh`, `mmq-vec-dot.cuh`, `mmq.cuh`, `mmq-config.cuh`, `mmq-few.cu`,
`quantize-types.cuh`, `quantize.cu`, `vecdotq.cuh`, `common.cuh`, `ggml-hip/CMakeLists.txt`, `ggml-cuda.cu`.
Delivery block `0003` owns the quantize dispatch; `mmq` band boundaries (`GREEDY-PURITY.md` §118 / r419), the
routed-expert GEMM (`0006`) and MMB paths must survive.  Union the layout where compatible, keep every band
boundary; run `test-logits-width-probe RS=0`, `gate-prefill-logits.sh`, `test-backend-ops -o MUL_MAT/MUL_MAT_ID`.

### T-203 · BF16 GDN decode fusions (7 shared files, HOP-4)

`127699c61` touches `gated_delta_net.{cu,cuh}`, `norm.{cu,cuh}`, `ssm-scan.cu`, `ggml-cuda.cu`, `ggml.c`,
`fusion.cu`, `tests/test-backend-ops/fusion.cpp`.  BF16 is first-class: union, never narrow delivery BF16 or
GDN fusion paths; keep the delivery `gate-gdn-epi` oracle and run it plus the op matrix/prefill logits.

### T-204 · Hint injection for tools (8 shared files, HOP-5)

`2bd161d32` touches `common/arg.cpp`, `common/chat.{cpp,h}`, `common/common.h`, `common/common.cpp`,
`tools/server/server-common.{cpp,h}`, `server-context.cpp`, `tools/server/README.md`.  Add upstream's capability
without removing delivery chat/CLI options; regenerate generated docs (`check-gen-docs.sh`) folded into the last
official block touching `arg.cpp`; run `test-chat`, `test-arg-parser`, server gates.

### T-205 · MMVQ src1 grouping (7 shared files, HOP-5)

`e251ff1fd` touches `mmvq.cu/.cuh`, `ggml-cuda.cu`, `tests/test-backend-ops/fusion.cpp`,
`tests/test-backend-sched.cpp`, `fusion.cuh`.  Delivery `mmvq.cu` has ksplit/row-concat/rows-per-block paths and
`mmvq-moe.cu` fused GLU with `gate_ids`; a competing dispatch hunk is a stop-and-ask.  Preserve bands and
fusions; run width probe, `MUL_MAT_ID`, `FLASH_ATTN_EXT`, coherence.

### T-206 · Inkling2 OUT_PROD depth mix (10 shared files, HOP-6)

`cbe12fcef` touches `src/models/inkling2.cpp`, `inkling2.{cu,cuh}`, `llama-graph.{cpp,h}`, `llama-cparams.h`,
`common/arg.cpp`, `ggml-cuda.cu`, `ggml-sycl.cpp`, `tests/test-backend-ops/fusion.cpp`,
`test-llama-archs.cpp`.  Delivery block `0011` owns the Inkling 2 decode fusions (`depth_mix_pre_f32`, loop
controller, FILL/PAD).  Keep the delivery graph/kernels unless an op-level A/B shows upstream wins (D502); run
`gate-inkling-decode.sh`.

### T-207 · Embeddings: mtmd -> `llama_batch_ext` (HOP-8) and server pool span API (HOP-10)

`cc69a1f76` touches `common/common.{cpp,h}`, `llama-context.cpp`, `llama-graph.*`, `llama-ext.h`,
`server-context.cpp`, `tools/mtmd/**`; `aa23e8815` touches `llama-ext.h`, `llama-graph.{cpp,h}`,
`server-common.{cpp,h}`, `server-context.cpp`, `server-task.h`, `tools/server/README.md`.  The delivery owns
`n_embd_out_impl` / embeddings row-width (`gate-embeddings.sh`, r486) and server admission/parking (block
`0016`).  Keep both capabilities; widen, never rename/narrow; run `gate-embeddings.sh`, server gates,
`test-server-component`.

### T-208 · GLM-5.4 model family and HGGC backend (HOP-8/9)

`29bf7a1b2` touches `llama-arch.cpp`, `llama-model.cpp`, `llama-model.h`, `llama-ext.h`, `llama-quant.cpp`,
`common/fit.cpp`, `models/models.h`, `tests/test-llama-archs.cpp`; `5f8595928` adds a backend across
`ggml/CMakeLists.txt`, `ggml/include/ggml-cuda.h`, `ggml-backend-reg.cpp`, `ggml-cuda/common-context.cuh`,
`common-math.cuh`, `common-reduce.cuh`, `common.cuh`, `mm.cu`, `mmq-config.cuh`, `quantize-types.cuh`,
`ssm-scan.cu`.  Append rows/fields, re-read positional inits, never shift delivery enums (T-1/T-6); keep the
delivery backend target/arch-split wiring and CUDA dispatch tables consistent.

### T-209 · Compute GLU in place (HOP-7)

`fea8bb72b` touches `ggml/src/ggml-alloc.c`, `tests/test-alloc.cpp`, `fusion.cu`, `ggml.c`, `ggml-cpu/*`,
`tests/test-backend-ops/attention.cpp`.  Delivery owns `ggml_op_can_inplace`, the GLU in-place fusion and
`gate-glu-inplace.sh` (unit leg + compute-buffer saving + ON/OFF text).  One union with delivery priority; do
not reduce the saving or drop a gate arm.

### T-210 · FA instance trimming and soft-max sweep fusion (HOP-9/10)

`3829b077c` trims unused `ncols2` FA instantiations in `fattn.cu/.cuh`, `fattn-mma-f16.cuh`,
`template-instances/generate_cu_files.py`; `e4b54f391` fuses soft_max sweeps across `ggml.c`, `ggml-cpu`,
`tests/test-backend-ops/attention.cpp`.  Never lose a delivery FA instance (`preserve.py`); run the FA op
matrix on 3 devices and `gate-prefill-logits.sh` (softmax is prefill-numeric).

### T-211 · Host-resident MoE mmap prefetch skip (HOP-10)

`38eff1303` touches `src/llama-model.cpp`, `src/llama-context.cpp`.  Delivery owns host-resident MoE / `-lme` /
`--host-experts` placement and the loader's mmap path.  Union the capability without changing default placement
or the loader's residency/validation; run `gate-host-pool.sh`, `gate-uma-experts.sh` (as applicable) and a MoE
model-load arm.

### T-212 · `argsort` global memory and `IM2COL` non-contiguous src0 (HOP-4/7)

`532f04bf6` replaces shared-memory argsort for wide rows, touching `argsort.cu`, `ggml-cuda.cu`, `ggml-common.h`?,
tests; `892a853fd` allows non-contiguous src0 in IM2COL.  Keep delivery op dispatch tables and tensor-copy/stride
assumptions; run the op matrix (`ARGSORT`, `IM2COL`, `MUL_MAT`) on 1 and 3 devices.
