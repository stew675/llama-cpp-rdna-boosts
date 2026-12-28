# TRAPS — what has already been paid for

**Read this before the first carry.**  The full binding trap lists are:

* [`archive/work/upstream-rebase-261206/TRAPS.md`](../../../archive/work/upstream-rebase-261206/TRAPS.md) (T-1…T-78)
* [`archive/work/upstream-rebase-261220/TRAPS.md`](../../../archive/work/upstream-rebase-261220/TRAPS.md) (T-100…T-110)
* [`archive/work/upstream-rebase-261224/TRAPS.md`](../../../archive/work/upstream-rebase-261224/TRAPS.md) (T-200…T-211, binding)

The rule: **a trap that has bitten twice is recorded here, not in a session's memory.**

---

## §A — the carried traps most relevant to this delta

| trap | is | where it bites here |
|---|---|---|
| **T-1** upstream adds a row, the delivery keeps its own table | the archetype; bulk of mechanical work | `common/arg.cpp`, `src/models/*`, `llama-arch.cpp`, `ggml.h` op/backend enums, tests |
| **T-2** a merge drops a whole *definition*, keeping call sites | builds green by luck, or fails at link | `src/llama-context.*`, `llama-graph.*`, `models/qwen*.cpp`, `common/sampling.cpp`, FA/mm files |
| **T-3** an auto-merged hunk is semantically wrong and the build cannot see it | **read every hunk in every file both sides touched**, even auto-merged | 37 shared files |
| **T-4** signature drift is where silent bugs live | param order, type, `const` changes | `fa786e7e9` (BF16 activations), `fd36a77cf` (sampling), `a83f1919f` (FA workaround) |
| **T-5** a half-resolved merge is the worst state to inherit | abort before staging; `reset --hard` after | every hop boundary |
| **T-6** positional initialisers shift when a field is inserted mid-struct | append, always; re-read every positional init | `llama.h`, `llama-cparams.h`, `common_params`, model classes |
| **T-10** a gate can be VACUOUS and read green | the arm belongs to a later block, or another fusion owns the width | `gate-fast-topk-penalties`, FA/MM gates |
| **T-20** `-lv` is chosen by the arm | text: no `-lv`; census: `-lv 4`; **`-lv 3` is the trap** | every arm |
| **T-21** pin `HIP_VISIBLE_DEVICES` | the iGPU is a HIP device | every multi-device arm (`0,1,2`; x8 pair `0,2`) |
| **T-23** a fresh-process comparison needs `ROCBLAS_USE_HIPBLASLT=0` | that run only | every "is it the library?" question |
| **T-25** `test-backend-ops` modes: default=correctness, `perf`=timing, `support`=probes | a perf claim from default mode is not a measurement | MMQ/FA/sampling changes |
| **T-30** **a replacement is invisible to every gate** | the whole reason `preserve.py` exists | `fa786e7e9`, `fd36a77cf`, `3c13a6e30`, `c75707e2f` |
| **T-32/T-33** BF16 K/V **and** BF16 arithmetic are both required | — | `fa786e7e9` (`--act-type bf16`), BF16 GDN/FA paths |
| **T-42** **the snapshot is a moving target** | pinned `96585a55b`; re-check `origin/master` at session start | every session |
| **T-43** `preserve.py --after <upstream>` must be the **ladder position**, never `master`'s tip | — | every guard run |
| **T-62** two MoE caches with one name | upstream `src/llama-moe-cache.cpp` vs delivery CUDA `moe-expert-cache.{cu,h}` | `3bc92c891` (upstream cache/fit — keep separate/dormant, D402) |
| **T-70** the "all carried" check reads false if you diff ranges | use `hop.sh`'s `-x` trailer verification | every hop |
| **T-72** `patch-id`/T-3 multiset lies if fed the wrong reference | left side = delivery set tip `6a7539b8c` | every hop |
| **T-74** a resolution can drop delivery code in the same hunk that adds upstream's | per-line `grep -Fxq` check, account each missing line | every conflicted hunk |
| **T-76** `pkill -f build-llama-rocm` kills remote builds | `setsid nohup ssh … &`, poll logs | cross-arch arms |
| **T-80** `fusion.cu/.cuh` are deleted in the delivery; port matcher hunks into `ggml-cuda-try-fuse.*` | never resurrect the file | any `fusion.cu` modify/delete |
| **T-87** draft compute-buffer sharing | delivery r563 Meta decline + kill switch | `fa786e7e9` touches context/graph |
| **T-88** mixed K/V dispatch | — | `tests/test-backend-ops/attention.cpp` unions |

---

## §B — new traps, specific to this delta

### T-300 · `--act-type bf16` BF16 activations (`fa786e7e9`, 20 shared files, HOP-3)

The largest conflict of the delta.  It touches CLI, `common`, `llama.h`, `llama-cparams.h`, context/graph/model,
four model files, generated docs and llama-bench.  The delivery already ships native BF16 K/V, BF16 arithmetic,
BF16 GDN/FA paths, qwen4exp graphs and its own CLI options.  **Union** upstream's opt-in activation type into
the delivery's layout without narrowing any delivery BF16 path or moving a default-on numeric arm.  Check every
positional `llama_cparams`/`common_params` initializer (T-6), preserve every delivery arg option and generated-doc
line, fold doc regeneration into the last official block touching `arg.cpp` (never `0300`), run
`scripts/check-gen-docs.sh`, `test-arg-parser`, `test-chat`, `gate-prefill-logits.sh`, width probe and op matrices.
A competing numeric default is a D601 stop-and-ask.

### T-301 · Sampling top-k from logits (`fd36a77cf`, HOP-3, 3 shared)

Union with the delivery's exact top-k fast path/penalty arm and its census/self-check; never drop a delivery
sampler path or its tests.  Run `scripts/gate-fast-topk-penalties.sh`, `test-sampling`, `test-backend-sampler`,
`test-chat`, `check-offline-tests.sh`.

### T-302 · CUDA strided batched GEMM + skinny mul_mat (`3c13a6e30`, `c75707e2f`, HOP-2/3)

Both touch `ggml/src/ggml-cuda/mm.cu` and `tests/test-backend-ops/gemm.cpp`.  Keep every delivery MMQ/MMB band
boundary, quantize route, MMQ band and delivery test case.  Run `test-logits-width-probe RS=0`,
`gate-prefill-logits.sh`, `test-backend-ops -o MUL_MAT`/`MUL_MAT_ID`, coherence, cross-arch.

### T-303 · nvcc unroll workaround (`a83f1919f`, HOP-3, 5 shared FA/mmvf files)

Compiler-guarded workaround touching FA common/mma/tile/vec headers and `mmvf.cu`.  Keep every delivery FA
instance/band/GQA6 fold, `preserve.py` FA instance count unchanged; run `FLASH_ATTN_EXT` matrix, KLD and
width probe, and check HIP gfx1201/gfx1100/gfx1151 builds.

### T-304 · `--moe-cache-fit` early give-up (`3bc92c891`, HOP-2, `common/common.cpp`)

Upstream's cache engine stays separate and dormant (D402); keep the delivery slot-sched/MoE cache/defaults
authoritative while unioning the fix.  Run `gate-moe-cache-cli.sh`, `gate-host-pool.sh` where relevant.

### T-305 · Granite residual scale skip (`358311e5f`, HOP-2, `src/llama-graph.cpp`)

Additive graph condition; union with delivery graph hooks (MTP/host-expert/KV).  Model-load and coherence on a
granite model if available; default path unchanged.

### T-306 · SYCL/OpenCL/Vulkan and test files

Mostly additive backend files; keep delivery backend/arch-split wiring, dispatch tables and delivery test cases.
`tests/test-backend-ops/attention.cpp` (4 upstream hits) must keep the delivery mixed-K/V loop and derived-mask
cases; `gemm.cpp` (3 hits) must keep delivery routed-expert/HC/quant cases.  Cross-arch builds/coherence when a
shared kernel path or default-on change is reached.

### T-307 · Gemma4 per-layer input embeddings (`54fa06524`, HOP-1)

Model-side multi-device split fix; additive in `src/models/gemma4.cpp`.  No default numeric path dropped.

### T-308 · Generated docs

`fa786e7e9` adds `--act-type`; regenerate `tools/{cli,completion,server}/README.md` via `scripts/check-gen-docs.sh`
and fold into the last official block touching `common/arg.cpp` (never `0300`).
