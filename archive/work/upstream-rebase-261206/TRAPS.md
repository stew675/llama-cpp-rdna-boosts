# TRAPS — what has already been paid for

**Read this before the first carry.** Two sources:

* **§A — carried forward from `archive/work/upstream-rebase-261130/TRAPS.md`.** That file is 332 lines and
  is still the authoritative text (`T-1`…`T-51`); this file does not restate it, it says **which of them
  this re-base will meet and where**. Everything there is binding.
* **§B — new, specific to the `81a22ceb7 → 8e821c729` delta.** Measured 2026-12-06.

The rule: **a trap that has bitten twice is recorded here, not in a session's memory.**

---

## §A — the carried traps, mapped onto this delta

| trap | is | where it bites here |
|---|---|---|
| **T-1** upstream adds a row, the delivery keeps its own table | the archetype; expect the bulk of the mechanical work | `mmvq` band (#52, #148), arch/model tables (#32, #54, #72), `ggml.h` op enums (#84, #91) |
| **T-2** a merge drops a whole *definition*, keeping its call sites | builds green by luck, or fails at link | any file with a delivery helper defined below its use — `ggml-cuda-try-fuse.cu`, `mmvq*.cu`, `facttn*.cuh` |
| **T-3** an auto-merged hunk is semantically wrong and the build cannot see it | **read every hunk in every file both sides touched**, even auto-merged | the 90 shared files; the 28 real conflicts are the *easy* half |
| **T-4** signature drift is where the silent bugs live | param order, `bool`→`void`, `const void*` vs `const float*` | **#55, the decision-model API refactor** — a 12-file signature pass |
| **T-5** a half-resolved merge is the worst state to inherit | abort before staging; `reset --hard` after | every hop boundary — `PROCEDURE.md` §7.6 |
| **T-6** positional initialisers shift when a field is inserted mid-struct | append, always; re-read every positional init | `#84` (op/subtype), `#66` (the scale-argument rename), `qwen4exp`'s model class |
| **T-10** a gate can be VACUOUS and read green | the arm belongs to a later block, or another fusion owns the width | `gate-ple-conv.sh`, `gate-gdn-epi.sh`, `gate-hc-fusions.sh` after `#26`/`#76`/`#88` |
| **T-20** `-lv` is chosen by the arm | text/hash arms: no `-lv`; census: `-lv 4`; **`-lv 3` is the trap** | every arm |
| **T-21** pin `HIP_VISIBLE_DEVICES` | the iGPU is a HIP device | 3-GPU arms (`0,1,2`); the x8 pair (`0,2`) |
| **T-23** a fresh-process comparison needs `ROCBLAS_USE_HIPBLASLT=0` | that run only | every "is it the library?" question — and this delta's `#169` reduction change |
| **T-25** `test-backend-ops` modes: default=correctness, `perf`=timing, `support`=probes | a perf claim read from the default mode is not a measurement | `#45`'s maskless-MMA claim, `#141`'s few-row MMQ |
| **T-26** greedy text is a per-*device-count* reference on a tensor split | judge within one device count | every coherence arm at `-sm tensor` |
| **T-30** **a replacement is invisible to every gate** (the 8× FA loader) | the whole reason `preserve.py` exists | `#45`, `#141`, `#158`, `#167` — anything that touches a dispatch site |
| **T-32/T-33** BF16 K/V **and** BF16 arithmetic are both required; a BF16 `src1` reaching a `const float*` kernel computes garbage silently | — | **`#68` (the BF16 `supports_op` reject)** and `#114`, `#164` |
| **T-35/T-36** a fold/instance is an *instantiation*, not a copy; the mma instance structure is one untyped TU per shape with a runtime type-pair dispatch | — | `#45`'s maskless-MMA must go **into** the delivery's dispatch, not beside it |
| **T-42** **the snapshot is a moving target** | pin `8e821c729` in `release.json`-adjacent notes and in `HANDOFF.md`; re-check with `git rev-parse origin/master` at the start of each session | every session start |
| **T-43** `preserve.py`'s `--after <upstream>` must be the **ladder position**, never `master`'s tip | — | every guard run |
| **T-44** `preserve.py` pairing can report **phantom** losses after a big upstream MOVE | — | `#84`/`#91` (a big ggml-core move), `#112` (opencl 81-file split) |
| **T-48/T-50** a hop can drop a definition *and* can enable a kernel, both invisibly | — | after every hop |
| **T-51** a rename hop ports with two traps: the positional initialiser it shifts, and the helper it renames | — | `#66` |

---

## §B — new traps, specific to this delta

### T-60 · `ggml/src/ggml-cuda/fusion.cu` is a `modify/delete`, and it is the campaign's first real test

The delivery **deleted** `fusion.cu` (2 593 lines) in block `0011` and moved its content to
**`ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu`** (+4 071 lines). Upstream **modified** `fusion.cu` in two
commits:

| upstream | what it did |
|---|---|
| `94f17f659` (#32610) | few-row MMQ for NVFP4 — see HOP-5 #56 |
| `111f42974` (#33504) | **allows the short-conv fusion when `past` is the state cell** |

`git cherry-pick 111f42974` will therefore stop on a modify/delete conflict. **Neither `--ours` nor
`--theirs` is a resolution.** Port the hunk into `ggml-cuda-try-fuse.cu` by hand.

**And #33504 is not an upstream refactor — it is a bug fix the delivery needs.** Upstream's message says
the fusion *never matched in decode* since the recurrent states became read in place from the cache
(upstream issue #33424). Measured on the delivery tree at `97fade180`:

```
$ git show 97fade180:ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu | grep -n 'past_is_cell\|args.run  '
3153:    args.run          = cur_in_place || Ts <= 8 ? Ts : 1;
```

— the pre-fix form, and no `past_is_cell` anywhere. **The delivery has the same dead fusion.** Adopt it,
then prove it with a census (the matcher decides; a matcher change moves no hash, so a text arm is
vacuous): `GGML_CUDA_FUSE_TRACE` / `GGML_CUDA_CONV_DEBUG` must show the short-conv fusion **firing** on a
decode shape where it previously declined.

### T-61 · `0301` retires, but not by deletion alone

The block's two `qwen4exp.cpp` adaptations (dense-branch fall-through to the MTP head; the
`std::max<int64_t>(n_expert_used, 1)` guard on `n_ff_exp`) exist **because** the delivery restructured
that file. Deleting `0301` before porting them **silently drops the shared-loop MTP head on the dense
path**, and no gate reaches a dense Qwen4 (there is no dense Qwen4 checkpoint here — `0301`'s own message
says so). Port first, delete second, and prove with `check-rung-file-sets.py` + a Qwen4-35B-A3B text arm.
See `DECISIONS.md` **D201**.

### T-62 · Two MoE caches with one name — never grep "moe cache" and act on it

| | upstream's | the delivery's |
|---|---|---|
| file | `src/llama-moe-cache.cpp` (host side) | `ggml/src/ggml-cuda/moe-expert-cache.{cu,h}` (device side) |
| what | a host expert cache with `pread` direct I/O | a device slab: in-place band, gather, take-over promise, host pool |
| owner | upstream | block `0008` |
| gate | — | `scripts/gate-host-pool.sh`, `gate-gather-mask.sh`, `gate-moe-promise.sh` |

`2ed8d0971` (#33698) adds a **pipelined direct-I/O path to upstream's engine** (+471 lines). It must stay
upstream's engine. The delivery touches that file in exactly two places and both must survive:

1. `llm_split_mode_is_tensor_like(model.split_mode())` instead of `== LLAMA_SPLIT_MODE_TENSOR`
   (block `0300` relaxes the tensor split);
2. a `GGML_OP_RESHAPE` cross-check on `sel` for the #33133 upstream relaxation.

Do not unify their residency policies, do not route one through the other, do not "share the loader".
See `DECISIONS.md` **D202**.

### T-63 · `qwen4exp.cpp` is touched by **seven** delivery blocks

`0000, 0007, 0010, 0012, 0014, 0016, 0301` all have hunks in `src/models/qwen4exp.cpp`. Block **`0010`**
is the one whose *label* owns it (the qwen4exp hyper-connection layer). During a re-cut, a conflict there
must be attributed to `0010` unless the hunk is plainly iface (`0000`) or loader (`0012`) — and a hunk
misattributed upward closes a symbol the later block needs (`scripts/recut-chain.py`'s R1/R2 repairs exist
for exactly this; `TODO` #422 is the r383 incident).

### T-64 · Upstream's file-split churn pollutes any `--stat` reasoning

Three commits in this delta are pure *file moves*, and they will make a `git diff --stat` look catastrophic
for no behavioural reason:

* `d8c5a344f` **opencl: split backend implementation by operation** — **81 files**;
* `59b716523` / `9b811bab3` / `72a780e6a` — hexagon conv kernels moved to separate files;
* `fe` — `ggml/src/ggml-vulkan/ggml-vulkan-debug.cpp`, `flash_attn*.comp` shader churn.

Do not infer conflict severity from a diffstat. Use `CONFLICT-MAP.tsv` and `git merge-tree`.

### T-65 · `supports_op` is the delivery's *capability* gate, and an upstream reject disables it silently

Two upstream commits **narrow** `supports_op`:

* `3fcb10c06` (#33190) — **reject BF16 inputs** for ops without a BF16 kernel (CPU, CUDA);
* `aa6dbb713` (#33383) — reject non-contiguous `src` in `XIELU` and `LEAKY_RELU`.

The delivery ships BF16 K/V *and* BF16 arithmetic across the FA and hc families, so a blanket reject
**removes delivery paths from the graph** — and the failure mode is not a wrong number, it is a path that
is never taken, so **no text arm on a shape that still works will see it**. Resolution is not "take
upstream's reject": it is *upstream's reject as the fallback, with the delivery's BF16 ops in the allow
set*, proved by `test-backend-ops -o <op> -p type_a=bf16` (the `support` mode, T-25) and
`scripts/check-shlib-symbols.sh`. Any delivery BF16 op that cannot be proved supported is a
**stop-and-ask**.

### T-66 · A global argument rename is not a no-op where the delivery uses positional forms

`800ae7e23` (#33431) renames the `mul_mat` scale arguments after their operands across ggml. Upstream's
own call sites are named-argument or single-position, so for upstream it is textual. The delivery's MMQ/
MMVF/MMB/MoE call sites include **aggregate and positional initialisers** where the *order* is the
contract (T-6). Do the rename as one dedicated pass, then re-read every delivery call site that builds the
argument by position.

### T-67 · This delta contains four commits that change *which kernel* a shape takes

`#45` (maskless FA → MMA on RDNA), `#56` and `#141` (few-row MMQ for NVFP4 / F8_E4M3), `#167`
(`MUL_MAT_ID` skips slots with id −1), plus `#148` (a Vega20 MMVQ→MMQ band row). Every one of them is
**text-blind**: the numbers are identical and only the kernel choice moved, or the choice moved in a band
no text arm reaches. The oracle for each is a **census or an op-level probe**, never `llama-cli`:

* `#45` → `gate-prefill-logits.sh --family-switch` (a dispatch change is not bit-identical even at
  constant `ncols`: `ncols1` feeds `ntiles_x` → `blocks_per_wave` → `pick_parallel_blocks`);
* `#56` / `#141` / `#148` → `test-logits-width-probe RS=0` on the arch, **including the 256-cell boundary**
  (`GREEDY-PURITY` §118: a cap below `MMVQ_MAX_BATCH_SIZE` splits the family inside the decode band);
* `#167` → `gate-gather-mask.sh` (the used-expert bitmap must report the same set).

### T-68 · Do not re-derive the F8_E4M3 instance question

`#141` and `#164` (metal native F8_E4M3) reopen the F8 story. The delivery's position is recorded and
recent: the typed-instance FA port's q8_0 prefill loss was reproduced and localised (`TODO` #403), and the
`f8_e4m3` tile instance is dead at every point (`preserve.py`'s UNREACHABLE arm). Do not reintroduce a
never-reachable tile instance to "support" an upstream F8 change, and do not re-run a prefill A/B to
rediscover #403 — read it.

### T-70 · The hop's "all commits carried" check reads FALSE if you diff the ranges — and `hop.sh --continue` used to lie about it

`git log --oneline <range> --not rebase-261206/carry` is **never empty** after a cherry-pick carry: cherry-pick
rewrites the sha, so every carried commit still looks "missing" by identity.  A session that uses it as the
exit criterion either chases a phantom loss or waves through a real one.  Measured at HOP-1, 2026-12-06:

* correct check: `git rev-list --count <prev carry tip>..HEAD` equals the hop's N, the **subject set** equals
  the upstream range's, and per-commit `git patch-id --stable` matches (only the commits that were *resolved*
  differ — HOP-1: 20 of 21 identical, `616c931e4` differs by its union);
* **`tools/hop.sh --continue` was a no-op stub until HOP-1**: it set `TOTAL=0`, looped over an empty commit
  list, printed `carried -- tree <sha>` and exited **0** with `CHERRY_PICK_HEAD` still pending — HOP-1 had
  10 of its 21 commits silently uncarried behind a success exit.  Fixed in three parts:
  (a) it records the hop's `range=` and `start=` in `.git/hop-range`, and `--continue` completes the pending
  pick and then carries the **rest of the range**; (b) a genuinely empty pick (git left `CHERRY_PICK_HEAD`
  and an index identical to `HEAD`) is skipped and recorded as `skipped=<sha>`, while a pick git *refuses*
  to start (a merge commit without `-m`, a bad patch) is reported with git's own message and **never**
  skipped; (c) **`carried -- tree` is now printed only after the tool verifies that every commit of the range
  carries its `-x` trailer or a skip record — otherwise it exits 2 and lists what is missing.**  Old-format
  runs may still be resumed by hand (`GIT_EDITOR=true git cherry-pick --continue`, then a second `hop.sh` run
  from that commit).  `PROCEDURE.md` §3/§3.3 carry the contract.

**Before believing any "carried" line, count the commits.**

### T-69 · The MoE expert-cache **residency prior** must be pinned on every MoE A/B

Residency selects the MoE kernel set and the sets are **not bit-identical** (`GREEDY-PURITY` §89). Every
MoE arm in this campaign — especially HOP-11, which is a MoE-heavy hop — pins `MOE_EXPERT_HEATMAP=load`
before comparing text.

### T-71 · A hop that carries an upstream **CUDA kernel** change is text-blind in principle — buy the op matrix

`019951ec4` (#33187, one thread per row for `soft_max`/`sum_rows` on short rows) is in the delivery's default
decode path from HOP-1 on.  Nothing in the text arms can prove such a change correct: identical text only
says the sampled tokens did not move.  The instrument is the changed kernel's own op matrix
(`test-backend-ops -o SOFT_MAX,SUM_ROWS`, `256/256` at HOP-1) **plus** the cross-arch text arm when the
kernel is one every arch runs.  Do not record a bare coherence PASS for a hop whose only change is a kernel.

### T-72 · `git patch-id --stable` and the T-3 multiset both lie if you feed them the wrong reference

Two independent misreads, both paid for at HOP-2 (2026-12-06) and both able to cost a session:

* **`patch-id` is not a resolution test.**  The id folds in each file's `index` blob hashes and its hunk
  offsets, so a **cleanly applied** commit reads "different" whenever the delivery also edits the touched
  files.  HOP-2: **4 of 6 clean carries** read `RESOLVED` for that reason alone, with byte-identical
  `^[+-][^+-]` content.  Diff the content first; only a content difference is a resolution.
* **The T-3 line-multiset check must take its LEFT side from the delivery set's tip** (`release.json.tip`),
  never from the previous hop's carry tip: from HOP-2 on the carry tip already contains upstream's earlier
  hops, so `base→carry_tip` is upstream's work plus the delivery's and the check reported **176 of 179**
  files as `DIFFERS`.  With the delivery tip as the reference it read 20/24 identical, and the 4 real ones
  each had **0 delivery-side lines missing**.  `PROCEDURE.md` §3.3 carries the corrected loop.

**Grade a `DIFFERS` by the count of delivery-side (`<`) lines in the two multisets**, not by the file name:
0 = every delivery line survived (the difference is upstream's own lines, removed upstream or relocated by a
delivery refactor — one ledger sentence); >0 = a lost or re-expressed delivery line, and the hop stops.

### T-73 · `gate-fused-probe-splits.sh` has two box-specific traps, and neither is the hop's fault

* **`NGPU=1` (the default) OOMs at model load on this box** for the gate's own default model (Flash-Next
  IQ4_NL: `a 67591.54 MiB device allocation failed` on a 32 GiB card, so no arm ever starts and every arm
  reads "the server did not come up").  Run it with **`NGPU=3`**; its `SPLITS_MAX` derivation is `NGPU`-aware.
* **Its FIXTURE ladder is red for a pre-existing reason** (`TODO` #444): `test-llama-archs -a <arch>` aborts
  in `ggml_cuda_pool_vmm::free` ← `bf16_src1_buf_del` ← `ggml_cuda_mul_mat_id` for 9 arches,
  `GGML_CUDA_BF16_SRC1_CACHE=0` clears it, and the identical abort reproduces on the HOP-1 tree — so the
  class is the r414 LIFO rule at a second site, not the hop.  Grade the gate on its seven **server** arms and
  record `REPORTED` with the fixture finding named; never record `PASS` for the whole gate until it is green.

### T-74 · A resolution can drop delivery code in the SAME hunk that adds upstream's — and only the per-line check sees it

Paid for at HOP-3 (2026-12-06).  `6fd26a7ea` (#33322) turns `unary_cuda_strided`'s dispatch condition from
`ggml_is_contiguous(src0)` into `... && ggml_is_contiguous(dst)`; the delivery's **HC16 producer-slot setup**
(`dst16` / `store_f32`, the `ggml_cuda_mmb_bf16_*` reservation) lived in the same conflict region, in the
"ours" side of that hunk.  A first pass that takes upstream's line and moves on loses the whole setup block,
and **nothing in the build, the FA matrix, the coherence arm or the guard reports it**: T-3's multiset check
shows "delivery lines missing" only if you read it, and `preserve.py` tracks names, not bodies.  The failure
mode is an *unfilled producer slot* — a wrong-answer defect in the HC16 path (the class of issue #431), i.e.
exactly the defect `gate-mmb-hc16.sh` exists to pin, and that gate only runs on gfx1151 (it refuses other
archs), so a gfx1201-only session cannot see it either.

**Do this after resolving any hunk, before `git add`**: per file, take the delivery's own `+` lines
(`git diff <base> <delivery tip> -- <file> | grep '^+'`) and require each to be present verbatim
(`grep -Fxq`).  HOP-3's report: 8 lines "missing" in `unary.cu`, all of them *signature/launch lines
re-expressed* to carry upstream's four added stride parameters — and one whole block genuinely lost, which
the check surfaced.  The rule: **every "missing" line must be accounted for individually, by name**, not by
the file's overall verdict.

### T-75 · The re-cut's conflicts are not the hop's conflicts — derive the rung, do not hand-merge it

Paid for at HOP-8's re-cut (2026-12-06).  A hop resolves the union **against the delivery's file**; a re-cut
replays the **block patch** against **upstream's rewritten file**.  Where upstream restructured a file a block
*moves*, the two are unrelated shapes: block `0000` moves `struct server_context_impl` out of
`server-context.cpp` (a 4134-line delete) and block `0016` re-adds its own (a 5344-line add), so replaying either
against upstream's changed file produced a conflict whose *theirs* side was a 5-line call and whose *ours* side was
163 lines.  Hand-merging that is guessing.

**The mechanical answer**: a file's rung at block `N` is **the carry tree's version with every LATER block's hunks
reverse-applied**:

```bash
git checkout rebase-261206/carry -- <file> && git add <file>          # the final union
for b in <later blocks, DESCENDING>; do
    git apply -R --3way --include='<file>' patches/$b-*.patch         # strip that block's contribution
done
```

It is exact by construction (the last block's rung IS the carry file), and it needed four files at HOP-8:
`server-context.cpp`, `qwen4exp.cpp`, `unary.cu`, `llama-kv-region.cpp`.  A conflict inside a reverse-apply is
then a real union decision, and there were only two (both in `server-context.cpp`, both the "deleted region that
upstream had edited" shape).  `git apply -R --3way` needs the file in the **index** (a worktree file alone reports
"does not exist in index"); `git add` it first, and resolve one file at a time (an unmerged index blocks the next
apply).

### T-76 · `pkill -f build-llama-rocm` kills the REMOTE builds

The pattern matches the **local** `ssh <box> 'cd ~/llama.cpp && ~/bin/build-llama-rocm'` command line, so a
`pkill` meant to stop a local build kills the ssh clients and SIGHUPs both remote builds — they die mid-way,
leaving `[88%]`-type log tails that look like a stall.  Start them as `setsid nohup ssh … &` with the log
redirected to a file, and poll the log; never pkill by that pattern (and note that a backgrounded `&` inside a
tool call dies with the call's process group — `setsid` is what makes it survive).

### T-77 · A temporary block's retirement needs FOUR file-set rows, and the credit register breaks FIRST

Two traps in one: (a) `check-rung-file-sets.py` reports `LOSS`/`SHRUNK` not only for the retired block but for
**every file upstream absorbed** — `0301` needed `conversion/qwen4exp.py`, `tests/test-chat.cpp` and block
`0000`'s two `src/llama-vocab.cpp` lines as separate rows; (b) `check-credit.sh` **exits 2 with no message** when
a `CONTRIBUTORS.md` row names a block whose patch no longer exists (it shells `ls patches/NNNN-*.patch` under
`set -euo pipefail` and dies silently), so the first sign is `validate-set.sh`'s bare "credit check failed".
Move the row to the block that carries the content now, and change its form (`author` → `register` when upstream's
commit is the contributor's).

### T-78 · A reused scratch build dir carries the PREVIOUS tree's libraries, and gate 47 could not see an undefined symbol

Paid for at HOP-8's re-cut (2026-12-06).  `~/llama-scratch/build-rocm-optional` is reused across trees (that is the
point: ccache), but llama.cpp's soname carries a patch level that moves with the build, so the dir held an old
`libllama-common.so.1.1.0` beside the current `.1.1.1` (same size, different stamp).  The new resolve step in gate 47
duly failed on the **stale** file and named two symbols (`llama_batch_ext_set_decision_order/-group`, the API
upstream renamed at HOP-5) that the current tree no longer references.  Fix: the gate deletes the versioned
libraries (`bin/*.so*`) before building — a scratch dir, so nothing is lost — and *then* judges what the build
produced.

The other half is the class this step exists for: a `.so` may carry undefined symbols, so the tree links, `all`
builds, `validate-set.sh` is green and gate 47 says PASS while the artifact's own gate dies at its first arm with
`symbol lookup error` (r443's `0101`).  Gate 47 now runs `scripts/check-shlib-symbols.sh`; **negative-test the check
itself** (a hand-made `.so` with one undefined symbol must fail it, exit 1 and name the symbol), because a green run
over libraries that resolve says nothing about whether the check can fail.
