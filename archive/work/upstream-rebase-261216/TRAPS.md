# TRAPS — what has already been paid for

**Read this before the first carry.** Two sources:

* **§A — carried forward.** The authoritative trap list is
  [`archive/work/upstream-rebase-261206/TRAPS.md`](../archive/work/upstream-rebase-261206/TRAPS.md) (T-1…T-78,
  itself carrying `archive/work/upstream-rebase-261130/TRAPS.md`). Everything there is binding; this section
  only maps the ones this delta will meet.
* **§B — new, specific to the `8e821c729 → c4b6890f8` delta.** Measured 2026-12-16.

The rule: **a trap that has bitten twice is recorded here, not in a session's memory.**

---

## §A — the carried traps, mapped onto this delta

| trap | is | where it bites here |
|---|---|---|
| **T-1** upstream adds a row, the delivery keeps its own table | the archetype; bulk of the mechanical work | `mmvq`/`mmq` bands, arch/model tables (`models.h`, `llama-arch.cpp`), `ggml.h` op enums, server tables |
| **T-2** a merge drops a whole *definition*, keeping its call sites | builds green by luck, or fails at link | `ggml-cuda-try-fuse.cu`, `mmvq*.cu`, `fattn*.cuh`, `qwen4exp.cpp` |
| **T-3** an auto-merged hunk is semantically wrong and the build cannot see it | **read every hunk in every file both sides touched**, even auto-merged | the 146 shared files; the 55 real conflicts are the *easy* half |
| **T-4** signature drift is where the silent bugs live | param order, `bool`→`void`, `const void*` vs `const float*` | `d316259b1` (context compute buffers), `77e37107f` (BF16 result), `ad745b609` (Inkling layout) |
| **T-5** a half-resolved merge is the worst state to inherit | abort before staging; `reset --hard` after | every hop boundary — `PROCEDURE.md` §7.6 |
| **T-6** positional initialisers shift when a field is inserted mid-struct | append, always; re-read every positional init | `ggml.h` op/subtype enums, `models.h`, `qwen4exp` model class |
| **T-10** a gate can be VACUOUS and read green | the arm belongs to a later block, or another fusion owns the width | `gate-ple-conv.sh`, `gate-gdn-epi.sh`, `gate-hc-fusions.sh`, `gate-mixed-kv.sh` |
| **T-20** `-lv` is chosen by the arm | text/hash arms: no `-lv`; census: `-lv 4`; **`-lv 3` is the trap** | every arm |
| **T-21** pin `HIP_VISIBLE_DEVICES` | the iGPU is a HIP device | 3-GPU arms (`0,1,2`); the x8 pair (`0,2`) |
| **T-23** a fresh-process comparison needs `ROCBLAS_USE_HIPBLASLT=0` | that run only | every "is it the library?" question |
| **T-25** `test-backend-ops` modes: default=correctness, `perf`=timing, `support`=probes | a perf claim read from the default mode is not a measurement | BF16 result, FA K/V, mmq bands |
| **T-26** greedy text is a per-*device-count* reference on a tensor split | judge within one device count | every coherence arm at `-sm tensor` |
| **T-30** **a replacement is invisible to every gate** (the 8× FA loader) | the whole reason `preserve.py` exists | `ca230f755` (common.cuh split), `6b6061a68` (header/instantiation reduction), `571cefad8` (server disk cache), `d316259b1` |
| **T-32/T-33** BF16 K/V **and** BF16 arithmetic are both required; a BF16 `src1` reaching a `const float*` kernel computes garbage silently | — | `3f4c934b9`, `a16e31ea3`, `96ffc6887`, `279ba5e94`, `77e37107f` |
| **T-42** **the snapshot is a moving target** | pin `c4b6890f8`; re-check `git rev-parse origin/master` at the start of each session | every session start |
| **T-43** `preserve.py`'s `--after <upstream>` must be the **ladder position**, never `master`'s tip | — | every guard run |
| **T-44** `preserve.py` pairing can report **phantom** losses after a big upstream MOVE | — | `ca230f755`, `6b6061a68`, `571cefad8` |
| **T-62** two MoE caches with one name | upstream `src/llama-moe-cache.cpp` vs delivery CUDA `moe-expert-cache.{cu,h}` | 10 upstream MoE-cache commits; see T-85 |
| **T-63** `qwen4exp.cpp` is touched by many delivery blocks | block `0010` owns the label; iface `0000`, loader `0012`; re-cut attribution | upstream 7 commits to `qwen4exp.cpp`; see T-84 |
| **T-70** the "all carried" check reads false if you diff ranges | use `hop.sh`'s `-x` trailer verification | every hop |
| **T-71** a hop that carries an upstream CUDA kernel change is text-blind | buy the changed kernel's op matrix + cross-arch text | `4f9c6e7bf`, `8d406b03c`, `fe1563f36`, `3f4c934b9`, `96ffc6887` |
| **T-72** `patch-id` and the T-3 multiset both lie if fed the wrong reference | left side = delivery set tip `5c0a68813`, not prev carry tip | every hop |
| **T-74** a resolution can drop delivery code in the same hunk that adds upstream's | per-line `grep -Fxq` check, account each missing line | every conflicted hunk |
| **T-75** the re-cut's conflicts are not the hop's conflicts | derive a file's rung by reverse-applying later blocks from the carry tree | every re-cut |
| **T-76** `pkill -f build-llama-rocm` kills remote builds | `setsid nohup ssh … &`, poll logs | cross-arch arms |
| **T-77** a temporary block retirement needs four file-set rows; credit register breaks first | — | `0301` is already retired; verify only |
| **T-78** a reused scratch build dir carries stale libraries | gate 47 deletes `bin/*.so*` before building | optional gate / final re-cut |

---

## §B — new traps, specific to this delta

### T-80 · The delivery deleted `fusion.cu` / `fusion.cuh`; upstream modified them in 18 commits

Block `0011` moved the dispatcher to `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu` / `.cuh` and added
`fusion-predicates.cuh`. The delivery tree has **no** `ggml/src/ggml-cuda/fusion.cu` or `fusion.cuh`
(`git ls-tree 5c0a68813 -- ggml/src/ggml-cuda/ | grep -i fusion` shows only `fusion-predicates.cuh`).
Upstream modified both in **18 commits** (`a8fd0643e`, `4f9c6e7bf`, `422534bd7`, `7b9a6d7ec`, `e4a2ac751`,
`5feeada59`, `79fb30779`, `518c1ccd1`, `279ba5e94`, `8d406b03c`, `77e37107f`, `6b6061a68`, `e80a04cbb`,
`ca230f755`, `a16e31ea3`, `96ffc6887`, `3f4c934b9`, `ad745b609`).

A cherry-pick of any of them stops on a **modify/delete** conflict. **Never `--theirs` (do not resurrect
`fusion.cu`), never drop the commit.** Read the upstream hunk from `:3:ggml/src/ggml-cuda/fusion.cu` and port
it by hand into `ggml-cuda-try-fuse.cu` / `ggml-cuda-try-fuse.cuh` (or the owning kernel `.cu` if the hunk is a
kernel change), then stage the deletion of `fusion.cu`/`fusion.cuh` so the tree stays without them. The first
commit of HOP-1 (`a8fd0643e`) is exactly this shape.

### T-81 · Upstream splits `common.cuh` at #280 (`ca230f755`, 57 shared files)

Upstream moves ~1 384 lines out of `ggml/src/ggml-cuda/common.cuh` into new headers: `common-arch.cuh`,
`common-context.cuh`, `common-fastdiv.cuh`, `common-float.cuh`, `common-launch.cuh`, `common-math.cuh`,
`common-reduce.cuh`, and adds `mm.cu`/`mm.cuh`, `mmq-config.cuh`, `quantize-types.cuh` (also `6b6061a68`).
The delivery has +1 765 lines in `common.cuh` (plus its own `common-rdna-host.cuh` and cone headers from
r509). This is a **structural** change: take upstream's split (do not flatten it back), re-home the delivery's
additions into the matching new header, and preserve every delivery symbol. Run `preserve.py` and the full
build + op matrix on this hop. Coordinate with `#247 6b6061a68` ("reduce kernel instantiations and header
dependencies"), which creates `quantize-types.cuh` and touches the same files.

### T-82 · BF16 is heavily reshaped upstream in this delta — union, never narrow

Upstream adds BF16 across the stack: `77e37107f` (MUL_MAT / MUL_MAT_ID write a **BF16 result**; 33 shared
files), `3f4c934b9` (BF16 for SSM_CONV and GDN q/k/v), `279ba5e94` (BF16 DSV4 `hc_pre`/`hc_post`, CUDA
REPEAT), `a16e31ea3` (fuse a BF16 rope with its F32 cast; BF16 input for `rms_norm_mul_rope`),
`96ffc6887` (fuse a BF16 residual into MMVQ/MMVF), `d27708782` (faster BF16 RMS_NORM), `1f073164f` (one warp
per row for BF16 mat-vecs), `221f47fe6` (reduce F16/BF16 in their own type in NCCL AllReduce),
`3f380df20` (metal BF16 dst im2col). The delivery already ships BF16 K/V and BF16 arithmetic as a first-class
requirement (T-32/T-33). **Union**: upstream's new capability must not add a `supports_op` reject or a guard
that disables a delivery BF16 path; verify the delivery BF16 ops still report supported
(`test-backend-ops -o <op> -p type_a=bf16`, `support` mode) and keep `check-shlib-symbols.sh` in the ladder.
Watch for `ggml.c` `supports_op`/capability plumbing around BF16 dst types.

### T-83 · Upstream's PTQ1_0 ternary family meets delivery block `0009` (TQ1_0/TQ2_0)

Commit `dc93509ad` adds **PTQ1_0** (ternary at group 128) across `ggml.c`, quants, loader, `llama-quant.cpp`,
`tests/test-backend-ops.cpp`, `tools/quantize`. The delivery's block `0009` owns TQ1_0/TQ2_0 (contributor PR
#358, gate `gate-tq.sh`). Union: add PTQ1_0 as upstream's new type without renumbering or replacing the
delivery's TQ types or their predicates/instances; keep `gate-tq.sh` green; re-read every quant enum/switch
and positional initialiser (T-6).

### T-84 · `qwen4exp` deep changes: delivery wins, measure upstream additions; `0301` is already gone

`0301` was retired at the previous re-base (D201 of 261206); the two `qwen4exp.cpp` adaptations (dense-branch
fall-through to the MTP head, `n_ff_exp = std::max<int64_t>(n_expert_used, 1)`) live in block `0010` and must
remain. Upstream's new qwen4 work includes `218c576c8` (fused QKV fix), `d820375bd` (`ggml_conv_2d_dw_direct`
for the PLE conv — collides with the delivery's PLE conv fold), `d521ac526` (QSA attention through K/V row
lists — collides with the delivery's derived indexer/QSA path), `60322a5cc` (hc norm on layer device),
`e80a04cbb` (hc_pre weights inside kernel), `b046a8d2d` (Hadamard-folded weights for Qwen4-Exp),
`6d44fea7e` (Dflash2 support), `e24105dc9` (DFlash draft vocabulary export), `c0c90515a` (sanity checks).
**Default: the delivery's work.** Adopt an upstream change only when an op-level / four-axis A/B shows it
wins (D303); keep both arms and record owed measurements where not measurable now.

### T-85 · Upstream's MoE cache grew a lot — keep it separate and dormant

Ten upstream commits touch `src/llama-moe-cache.cpp` and related (`90a6562cd`, `9ffa84fc8`, `e58e01624`,
`ade310008`, `4f70dda52`, `16284da37`, `f8b2ea0be`, `864f14b86`, `d8f2a2a26`, `c4b6890f8`) — +1 791/−167.
They belong to upstream's host-side engine, not the delivery's CUDA slab (block `0008`), and `--moe-cache-mib`
must stay default off (D302). Keep the delivery's two adaptations in that file
(`llm_split_mode_is_tensor_like(model.split_mode())` for `-sm relaxed-tensor` and the `GGML_OP_RESHAPE` `sel`
cross-check). `b3f8560b5` ("Optimize MUL_MAT_ID for MOE cache") touches `quantize.cu`, `mmid.cuh`,
`mmq-few.cu`, `mmq.cu`, `mmq.cuh` — inspect whether it is upstream's cache's internals or reaches the
delivery's routed-expert path; do not let it route the delivery's cache through upstream's or move the
delivery's MMQ/MMVF band boundaries without the width probe (`INVARIANTS.md` r419 / GREEDY-PURITY §118).

### T-86 · Server disk cache (`571cefad8`) meets the delivery's server admission (block `0016`)

`571cefad8` adds server disk cache: +660 in `server-slot-sched.cpp`/`.h`, +51 in `server-context.cpp`, new
tests. Block `0016` owns the delivery's prompt admission, KV admission/full-stop, idle-slot parking, text
reuse and prefill progress there. **Union**: keep the delivery's scheduling/admission decisions in control
and add the disk cache as a storage/reuse capability; do not replace the delivery's slot scheduler with
upstream's shape or drop the census/knobs. Run `gate-kv-admit.sh`, `gate-park-idle-slots.sh`,
`gate-cache-ram.sh`, `gate-prefill-fairness.sh`, `gate-prefill-duty.sh`, `gate-server-text-reuse.sh`,
`gate-prefill-progress.sh`. Also watch `ab8c2a34c` (service mode .sock), `cb25b1e17`, `8ea3a8cca`
(`--no-chat-input-special`), `859587afd` (typed d1 answers).

### T-87 · `d316259b1` shares compute buffers between a draft context and its target — meets block `0013` MTP

`d316259b1` adds buffer-sharing between a draft and target context (`ggml-alloc.c`, `ggml-backend.cpp`,
`llama-context.{cpp,h}`, `tests/test-alloc.cpp`). The delivery has its own MTP draft family/adaptive work
(block `0013`) and context-sharing/ctx_other rules. Union: add upstream's capability without replacing the
delivery's draft-context ownership/adoption rule; check `gate-mtp-dev-rows.sh`, `gate-mtp-hnorm.sh`,
`gate-ckpt-reuse.sh`, `gate-draft-ctx.sh` if reachable (block 17 is withdrawn; do not confuse it).

### T-88 · Upstream adds q4_0/q8_0 K/V tile-kernel instances (`fe1563f36`) and changes the instance generator

`fe1563f36` adds q4_0 and q8_0 K/V tile FA instances (16 new `fattn-tile-instance-*` TUs) and touches
`template-instances/generate_cu_files.py` and `fattn-tile.*`. The delivery's block `0004` owns the FA family
and its mixed-K/V dispatch (`gate-mixed-kv.sh`, `ggml_cuda_fattn_tile_type_V`). Union: take upstream's new
instances and generator changes, keep the delivery's dispatch/selector and its retired/dead instance policy
(`preserve.py` reports unreachable dead weight). Run `test-backend-ops -o FLASH_ATTN_EXT`, `gate-mixed-kv.sh`
(a release build cannot reach mixed pairs — that gate builds its own variant), and `gate-prefill-logits.sh`.

### T-89 · `tests/test-backend-ops.cpp` has 54 upstream hits — the op matrix is the oracle

The delivery adds test structs/cases (5 structs, `ADD_ID`, etc.) and modifies many. Adding upstream's new
cases is mechanical (T-1), but **never drop a delivery case**; after each hop touching it, build
`test-backend-ops` and run the changed ops. Also `generate_cu_files.py` output is manual and committed: run it
from `ggml/src/ggml-cuda/template-instances/` and only intended instance files may appear (T-8).

### T-90 · The delta is large but mostly other-backend and UI — do not infer risk from diffstat

348 commits include 54k lines of `vendor/wuffs`, huge UI churn, SYCL/OpenCL/Vulkan/Hexagon/Metal work, and
several file moves. `CONFLICT-MAP.tsv` and `git merge-tree` are the sizing instruments, not `--stat`.
