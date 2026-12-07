# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this
file is stale — fix it before starting.

---

## 0. The one-line state

**HOP-1 through HOP-7 are CLOSED; HOP-8 is CARRIED (all 169 upstream commits are now on the carry chain,
tip `c63741289`, tree `e5fa872a`, ladder green) but NOT CLOSED — the REQUIRED re-cut has not been run.**
The only remaining work in the campaign is that cut.  `patches/` and `release.json` are still r443.

---

## 1. Where the climb is

| | |
|---|---|
| **campaign** | `wip/upstream-rebase-261206/` — re-base onto the 2026-12-06 snapshot |
| **delivery release** | **`v18-81a22ceb7-r443`** (amended 2026-12-06, **still untagged**), base `81a22ceb7`, tip **`90075cb0a`**, tree **`947a2145`** |
| optional artifacts | `0100` unchanged; **`0101` re-cut** sha `0551cc12ae57…`, tree alone `88f28be5…`, cumulative `f036207f…` (`release.json.optional_tree`) |
| **last closed hop** | **HOP-7** — 19 commits + 1 delivery fix (`5ca14aabb`) |
| **hop in flight** | **HOP-8** — carried (`c63741289`), **the REQUIRED re-cut is the next action and it has NOT been run** |
| **next action** | **the HOP-8 re-cut** (`PROCEDURE.md` §6): 19 blocks on `c59af87cb`, `0301` retires (D201), fold `1f2a5241f`/`f824199cb`/`5ca14aabb` |
| **carry tip / tree** | **`c63741289`** / **`e5fa872a44c51f31a72335d5a87df11602a5a4a1`** (169 upstream commits + 3 delivery fixes) |
| **upstream snapshot** | `8e821c729` — **pinned** (re-check `git -C ~/llama.cpp rev-parse origin/master`; if it moved, do **not** chase it, T-42) |
| **commits carried so far** | **169 of 169** (all; `74e7f4465` is skipped-as-already-in-tree -- the whole commit is in the delivery via `0301`) |
| **coherence reference** | 4B Q8_0, 3 GPU `-sm tensor`, `--seed 42 --temp 0`, no `-lv` → **`sha=1c5d32ac537d`** (identical on 1 GPU; 9B 1-GPU cross-arch = `aa6691ba9089` on gfx1201/gfx1100/gfx1151) — **no hop has moved either** |

**Policy (the maintainer's direction, 2026-12-06): the gate ladder runs at the END OF EVERY HOP**
(`PROCEDURE.md` §5.1, `DECISIONS.md` D204).  Every PASS is recorded against the TREE with
`scripts/gate-evidence.sh record --tree <tree>`; `show --tree 496f0abfd` lists HOP-7's seven PASS rows.

**Operational rule (the maintainer, 2026-12-06, `WORKLOG.md` 261206.020): start the `fingon` and `halo` builds
IN PARALLEL.**  Each is ~10-12 min and they were being serialised; run both `ssh … ~/bin/build-llama-rocm`
commands (e.g. two backgrounded ssh jobs, or one `bash -c` that backgrounds them) and then wait.

---

## 2. This session, in order

### Step 0 — preflight (2 minutes; do not skip)

```bash
cd ~/llama.cpp
git status                                     # MUST be clean, and no CHERRY_PICK_HEAD / MERGE_HEAD
git rev-parse --abbrev-ref HEAD                # must be rebase-261206/carry
git rev-parse HEAD                             # must be c63741289
git rev-parse HEAD^{tree}                      # must be e5fa872a44c51f31a72335d5a87df11602a5a4a1
git rev-parse rebase-261206/up                 # must be c59af87cb
git -C ~/llama.cpp rev-parse origin/master     # must still be 8e821c729 (T-42)
```

`~/llama.cpp/build-rocm` is built from tree `e5fa872a` (`all`, ROCm 10.2.0-gfx120X).  `~/llama-scratch`
is **untouched by this session**: clean at the cumulative optional tree `f036207f`.

### Step 0a — the HOP-6 load break is FIXED on the carry chain (`5ca14aabb`)

`gate-ple-conv.sh` at HOP-7 could not load Qwen4: `failed to find a compatible buffer type for tensor
blk.1.ple_conv1d.weight`.  **HOP-6's `3fcb10c06` (#33190) broke it**: both backends' `GGML_OP_SSM_CONV`
probe came to reject the F16 `[4, 8192]` weight, and the delivery's `LLM_TENSOR_PLE_CONV1D` placement hint
was `GGML_OP_SSM_CONV` (stale since the r441 fold).  The maintainer's call (2026-12-06): ship the one-line
`src/llama-arch.cpp` hint change to **`GGML_OP_MUL_MAT`** (upstream's own value) as a carry-chain delivery
fix.  Measured `gate-ple-conv.sh` PASS, texts byte-identical to the HOP-2 baseline.  **Owed to block `0000`
at the HOP-8 re-cut.**  `TODO` **#449** tracks the ladder gap that let it through (a `supports_op` narrowing
needs a model-load arm, not `test-backend-ops`).

---

### Step 1 — the carry is DONE; run the REQUIRED re-cut

HOP-8's carry is complete (`c63741289`): 10 commits carried, `74e7f4465` skipped as already-in-tree (the whole commit is in the delivery via
`0301`), the qwen4exp 3-hunk conflict resolved to the delivery's adapted file (D201).  The
carry's ladder is green (`LEDGER.md` HOP-8).  **The next action is `PROCEDURE.md` §6 — the re-cut — and
nothing else.**  The carry items, kept for the re-cut's reconciliation:

* `74e7f4465` **model: qwen4 (#33626)** — the change `0301` back-ported.  **D201**: port `0301`'s two
  `qwen4exp.cpp` adaptations (dense-branch fall-through to the MTP head; the
  `std::max<int64_t>(n_expert_used, 1)` guard on `n_ff_exp`) **into block `0010` FIRST**, then delete
  `0301`.  The delivery's graph stands (D205); upstream's `qwen4exp` hunks are largely the delivery's
  already.  `llama-vocab.cpp`'s only delivery difference is the `_l` local renames (benign).
* `c59af87cb` **cuda: batch contiguous concat slices** — `concat.cu` again, the same fold-match risk as
  `ff37ac728`: run `gate-ple-conv.sh` (it now loads the model).
* `#105` rpc, `#106` vulkan, `#109` ggml version bump, `#112` **opencl split (81 files)** — mechanical, but
  T-64/T-44: a file-move hop produces phantom `preserve.py` losses, so **read its output, do not just trust
  the counts**.

Then the re-cut (`PROCEDURE.md` §6):

```bash
cd ~/llama-cpp-rdna-boosts
# 1) FIRST fold 0301's two qwen4exp.cpp adaptations into block 0010 and delete patches/0301-*.patch,
#    then add the retirement row to patches/FILE-SET-RETIREMENTS.tsv.
# 2) apply-all.sh has NO --no-push and creates the branch itself -- do NOT pre-create it:
git -C ~/llama.cpp checkout --detach rebase-261206/up
RDNA_BRANCH=rebase-261206/set bash scripts/apply-all.sh ~/llama.cpp ~/llama-cpp-rdna-boosts
#    it applies patches/*.patch in name order (19 blocks), one `git am` commit each, and reports the tip
# 3) resolve block by block; the set tree MUST equal the carry tree e5fa872a (T-25)
scripts/make-patches.sh && scripts/make-release.sh
scripts/validate-set.sh && scripts/check-rung-file-sets.py && scripts/check-credit.sh
```

`0301` retires per D201/`TODO` #426: `n_default` **20 -> 19**, `n_temporary` **2 -> 1**, and
`patches/FILE-SET-RETIREMENTS.tsv` gains the retirement row scoped to `81a22ceb7 -> 8e821c729`.

**The three carry-chain delivery fixes that MUST fold in at this re-cut** (a re-cut rebuilt from
`patches/` without them loses them):

| commit | file | folds into |
|---|---|---|
| `1f2a5241f` | `tests/test-backend-ops.cpp` — upstream's parameter positions restored in `test_flash_attn_ext`, the delivery's `derived` trio appended (T-6) | block `0007` |
| `f824199cb` | `ggml/src/llama-cuda/fattn-common.cuh` — the fully-masked-group FA bitmap gated on `mask->ne[2] == 1` (`TODO` #448) | block `0004` |
| `5ca14aabb` | `src/llama-arch.cpp` — `LLM_TENSOR_PLE_CONV1D`'s placement hint is `GGML_OP_MUL_MAT` (the HOP-6 load break) | block `0000` |

### Step 2 — the guard, then the T-3 proof (mandatory, every hop)

```bash
cd ~/llama.cpp    # it shells out to git in the CWD
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261206/tools/preserve.py \
    --before 45b896262 5ca14aabb --after c59af87cb rebase-261206/carry
```

Hold the r443 baseline: **7 709 / 1 169 / 13 / 171 / 529**, exit 0, 0 LOST, 0 RENAMED.  **A `LOST` is a STOP.**
After the re-cut the guard's `--after` point is the re-cut tree; the counts must still read the same.

**The T-3 check measures the delivery set `90075cb0a`, not the previous carry tip** (`PROCEDURE.md` §3.3), and
grade every `DIFFERS` by the count of delivery-side (`<`) lines: 0 is a ledger sentence, above 0 stops the hop.
**The per-line presence check is not optional** (`TRAPS.md` T-74) — write `/tmp/delivery-lines.py` (inline in
`PROCEDURE.md`/the previous session's notes) and run it per file before `git add`.  A `MISS` line must be
accounted for **by name**.

### Step 3 — build and coherence

`cd ~/llama.cpp && ~/bin/build-llama-rocm` (`all`; the bin path is **`build-rocm/bin`**), then the 4B 3-GPU arm
hashed with `scripts/extract-generated.py`: it must read **`1c5d32ac537d`**, or `MOVED` plus the gate that
sanctioned it.

### Step 4 — the hop's own ladder (`PROCEDURE.md` §5.1)

Always: coherence, `gate-prefill-logits.sh` (canonical point, **existing** base, never `--record`),
`test-backend-ops -o FLASH_ATTN_EXT` (skip it **only** with the proof that no `ggml-cuda` file differs from the
tree it last ran on), `check-gpu-faults.sh`, plus the gates `AGENTS.md` names for what the hop touched.  HOP-8's
own: **a Qwen4-35B-A3B greedy-text arm** (the model now loads), `gate-ple-conv.sh` (the `concat.cu` commit),
and on the re-cut `validate-set.sh` + `check-rung-file-sets.py` + `check-credit.sh`.

`gate-fused-probe-splits.sh` stays `REPORTED` (fixture ladder red for `TODO` #444) and needs `NGPU=3` here; run
it only when the hop changes a probe decision.  `gate-mmb-hc16.sh` only runs on `halo` (gfx1151).

**The HOP-7 lesson, do not re-learn it: the plan can be wrong about which commits are T-6/T-4 cases.**  HOP-7's
`8c447d583` added no `ggml_op` value and `a89559540` did not touch `ggml_op_can_inplace`; read the commit, not
the plan row.  And a `supports_op` **narrowing** is a capability change: its oracle is a **model load** (a model
whose weight type the narrowing now rejects), not `test-backend-ops` (which builds its own tensors) — that gap
is why the HOP-6 break was invisible until HOP-7's `gate-ple-conv`.

### Step 5 — record and stop cleanly

`PROCEDURE.md` §7: `gate-evidence.sh record` rows → LEDGER row → rewrite this file → `DECISIONS.md` for an open
row → `TODO.md` for anything owed → `WORKLOG.md` entry (today's number + 1) → commit and push the delivery repo
→ `~/llama.cpp` clean, no cherry-pick/merge.

---

## 3. What the hops established (do not re-derive)

### HOP-7 (internal ops, view init, Inkling float4, flat CONCAT)

* **`8c447d583` (#33000) adds no `ggml_op` enum value.**  It adds `GGML_INTERNAL_OP_PARAMS`,
  `ggml_internal_op_id()` and the CPU `ggml_internal_saxpy` on the existing `GGML_OP_CUSTOM`; there is no T-6
  append and no positional initialiser moved.  The backends' half (`c1d374661`) adds `internal-ops.{cu,cuh}`
  and hooks `GGML_OP_CUSTOM` into the dispatch/`supports_op`.
* **`a89559540` (#25584) is a 1-line `ggml-backend.cpp` plan fix** (`this_size > 0` before a max_size split)
  plus a `test-alloc` test.  It does **not** touch `ggml_op_can_inplace`/`GGML_GLU_INPLACE` — `gate-glu-inplace`
  is not owed.  The delivery does not modify `ggml-backend.cpp` at all.
* **`994cc45e3` (#33507) is a union with two block sizes.**  Upstream's vectorised `depth_mix_f32` wants 192
  threads (`VEC = 4`, 576 float4 at n = 2304); the delivery's preloading `depth_mix_pre_f32` was measured at
  256 and covers `n <= 12*256`.  Keep `block_size = 192` for the fallback and a separate `pre_block_size = 256`
  for the preloading path (own launch params), and correct any "bit-identical to `depth_mix_f32`" comment to
  "the scalar (VEC = 1) form" — the VEC path accumulates in a different per-thread order.
* **`ff37ac728` (#33389) adds a kernel beside the delivery's, not over it.**  Keep
  `concat_transposed_src1_dim0` **and** `concat_non_cont_copy_elem`/`concat_non_cont_flat`; the `use_flat`
  dispatch lives in `concat_cuda`'s non-contiguous `else`.
* **A `supports_op` narrowing can make a model unloadable** and nothing in the per-hop ladder saw it: HOP-6's
  `3fcb10c06` rejected the F16 `ple_conv1d.weight` on both backends and the loader aborted.  The oracle is a
  **load**, and the delivery's stale placement hint was the latent defect (`TODO` #449).

### HOP-6 (the BF16 gate, the conv fix, and the multi-head-mask FA skip)

* **`TODO` #427's named instrument does not exist.**  `ggml_cuda_try_fuse_short_conv` has **no trace hook**, and
  `GGML_CUDA_CONV_DEBUG` belongs to the GDN conv folds -- so "`GGML_CUDA_FUSE_TRACE` must show the fold firing"
  cannot be done.  What works and is stronger: `test-backend-ops -o SHORT_CONV`, whose `test_short_conv` cases
  carry `fusion_test_nodes()` (a declining matcher FAILS the arm) **and** the `in_place=1` "past read in place
  from the state cell" shapes.  **82/82** per device.  Use that for #33504's class from now on.
* **The BF16 `supports_op` gate (#33190) does NOT disable nothing in the delivery** — HOP-7 falsified HOP-6's
  conclusion for the Qwen4 PLE weight (above).  The claim's scope was the narrowed ops' kernels; it did not
  cover the loader's *placement probe*, which builds a synthetic graph from `llama-arch.cpp`'s op hint.
* **The fully-masked-group FA bitmap is per-HEAD-blind**: it is classified from mask head 0 and applied to all
  of them, so it is only valid for `mask->ne[2] == 1` (fixed at `f824199cb`).  Any future change to
  `flash_attn_mask_to_KV_blocks`, to `kq_block_skip_packed`, or to a model that builds a per-head mask, owes
  `test-backend-ops -o FLASH_ATTN_EXT -p "mask_heads=[248]"` (44 cases, all must pass).
* **A test's positional arguments are part of the binding contract.**  The delivery had inserted its `derived`
  trio ahead of upstream's `q_head_padding`/`mask_heads`/`mask_padded`; `bool`↔`int64_t` convert silently, so
  195 cases ran as one degenerate pair and upstream's new `…, 0, 3` cases mis-set `q_head_padding` -- which,
  with #33172's new `q->nb[1] % 16 == 0` assert, **aborted the entire FA matrix at graph build**.  Fixed at
  `1f2a5241f`; both this and the bitmap fix are owed to the HOP-8 re-cut (blocks `0007` and `0004`).

### HOP-5 (the decision-model API and the MMQ family)

* **The decision-model API refactor (#33305) is an UPSTREAM rename, not a delivery feature.**
  `llama_decision_order` / `set_decision_order` / `set_decision_group` became
  `llama_pool_span_type` / `set_pool_span` / `set_attn_scope`, and **nothing in the delivery called them**, so
  the rename went through whole; the delivery's `llama_set_embeddings_nextn_from` (declaration **and** wrapper)
  sits beside the new span API.  A future hunk that "restores" the old enum is a defect.
* **`fusion.cu` stays deleted.**  It is a modify/delete on two commits (`94f17f659`, `111f42974`); the delivery
  moved its content to `ggml-cuda-try-fuse.cu` and, for the matchers, to `ggml-cuda.cu`.  Resolve by porting the
  hunk body into those files and keeping the deletion — never `--ours`/`--theirs` (T-60).
* **The four delivery-only call sites of a signature-changed ggml-cuda helper live in files upstream cannot
  see.**  `mmvq.cu` carries two `ggml_cuda_should_use_mmq_few()` callers the delivery moved there; the
  `dst`/`fusion` arguments of #32610 reach them and a compile is the only thing that names them.  When a
  later upstream commit widens a `ggml-cuda` helper's signature, grep `mmvq.cu`, `ggml-cuda-try-fuse.cu` and
  `moe-expert-cache.cu` **before** building (T-4).
* **The NVFP4 few-row path (#32610) is NVIDIA-Blackwell-only and unreachable on gfx1201.**  Its rows sit after
  the delivery's `mmq_few_use_wmma(cc)` early return, and its own gate is `blackwell_mma_available(cc)`;
  `mmq_few_wmma_supported()` has no NVFP4.  The reachable effect here is four call-site signatures — so the
  oracle is `test-logits-width-probe RS=0` (worst maxdiff **0** at P=32/1024/4096 + the 256-cell boundary) and
  the MUL_MAT/ID matrices, never a "new kernel is faster" claim.
* **`k_get_rows`'s 2×-stride bug (#33140) has NO counterpart in the delivery's `k_get_rows_batch_f32`** — that is
  a different kernel (one element per thread over columns).  Say so explicitly when a fix "looks portable";
  a silent non-port is indistinguishable from an absence.
* **RPC is upstream's code, and the delivery does not extend it.**  The only divergence is
  `RPC_PROTO_PATCH_VERSION`, which stays `12` (the fork's op table diverges, so a peer must refuse a mismatch);
  upstream resets it to `0` at its MAJOR bumps -- take the MAJOR, keep our PATCH.  A re-base that "tidies" it to
  upstream's value silently makes a delivery client accept an upstream server.  **Do not open delivery work for
  upstream's RPC behaviour** (no gate, no arm, no coverage row): carry `ggml-rpc*` as upstream writes it and
  re-apply nothing but that one constant.
* **`GGML_CUDA_RESTRICT` is defined ONCE, before `ggml_cuda_memcpy_1`.**  Upstream moved it off the PDL block in
  #33384; on HIP `GGML_CUDA_USE_PDL` is undefined so it is plain `__restrict__` and the FA matrix is a control,
  not a measurement of that commit.

### HOP-4 (the FA dispatch spine)

* **Upstream #32930's mask-less MMA dispatch is IN and measured, not assumed.**  A mask-less op
  (`!mask && head <= 256 && n_q >= 128`) now takes the AMD WMMA kernel's wide `(ncols1 = 64, ncols2 = 1)`
  launch.  The kernel guard keeps the delivery's `DKQ > 576` head cap and takes upstream's removal of
  `ncols2 == 1`; the chooser branch sits **after** the delivery's band-WMMA and spec-verify rules, so the
  decode/verify-band precedence (the GREEDY-PURITY band invariant) is untouched, and it honours the delivery's
  `GGML_CUDA_FA_WMMA_256` escape hatch.  Op-level A/B on gfx1201 (f16, `kv = nq = 5776`, mask-less):
  **hs=72 4306 µs vs 18906 µs tile (4.39×)**, **hs=40 2947 vs 13567 (4.60×)**; the branch also fires on
  gfx1100 and gfx1151.  `work/hop-4/fa-vision-dispatch-ab.txt`.
* **A mask-less FA shape has NO numeric oracle on this fleet** (`TODO` #446).  Do not close that row on a
  timing A/B.
* **The `test-backend-ops` console line for a case is `vars()`, not the constructor** — `-p` filters on it, and
  `-o UNARY` matches nothing (the unary ops are their own op names).
* **Upstream's Pascal DP4A mmvq row is `MMVQ_PARAMETERS_PASCAL_DP4A`, APPENDED** to the delivery's
  `mmvq_parameter_table_id` (never inserted after `GENERIC`: T-6 says never shift a value).

### HOP-2 / HOP-3

* **Upstream #33322's dst strides and the delivery's HC16 producer slot both live in `unary.cu`'s strided
  kernel.**  The union keeps upstream's `nb0..nb3` threading AND `dst16`/`store_f32`, with upstream's
  `src && dst contiguous` dispatch.  The oracle is `gate-mmb-hc16.sh` **on gfx1151 only** (`halo`).
* **A resolution can silently drop a delivery block that shares the hunk with upstream's addition**
  (`TRAPS.md` T-74, the HC16 block at HOP-3).  The per-line delivery-`+` presence check is the only
  instrument that sees it; run it per file before `git add`.
* **`7dca4a8da` (#33380) is DECLINED (D205): the delivery's PLE conv graph stands.**  The commit is on the
  chain as an **empty commit with a `Declined-by:` paragraph** — that is deliberate, not a missed pick.  Its
  `LLM_TENSOR_PLE_CONV1D` **placement hint** was amended at HOP-7 (`5ca14aabb`): the hint is upstream's
  `GGML_OP_MUL_MAT`, the graph is still the delivery's.  The hybrid-vs-retire question is `TODO` #445.
* **The `kv_rows` vec capability (#32520) is in, OFF by default.**  **Do not re-enable the rows form**:
  `INVARIANTS.md` r359 stands until someone measures it again.
* **`test-llama-archs` fixture aborts are pre-existing** (`TODO` #444) and keep
  `gate-fused-probe-splits.sh`'s fixture ladder red (`REPORTED`, never `PASS`).
* **`gate-fused-probe-splits.sh` needs `NGPU=3` on this box.**
* **T-3 must be measured against `90075cb0a`** (the delivery set), not the previous carry tip; and
  **`patch-id` is not a resolution test** (index lines/offsets).
* **Bundle transport**: `git bundle create … carry --not 90075cb0a` is ~820 KB for the 102-commit carry;
  `fingon`/`halo` fetch it as `hop<N>-check` and stay on the `rdna-boosts` branch.  Never push to the fork
  outside a release.

---

## 4. Open decisions (blocking)

**None.**  D205 is amended (the hint), still DECIDED (the graph).  D201–D204 stand.

---

## 5. Owed, not blocking

| what | when | where |
|---|---|---|
| `TODO` **#449** — the per-hop ladder needs a **model-load arm** when a `supports_op` narrowing lands (the HOP-6 Qwen4 load break) | next `supports_op` narrowing / the ladder's next revision | `TODO.md`, `WORKLOG.md` 261206.020 |
| `TODO` **#444** — the `test-llama-archs` fixture abort; costs `gate-fused-probe-splits.sh` its fixture ladder (`REPORTED`) | before any release that needs that gate green | `TODO.md` |
| `TODO` **#446** — the mask-less many-query FA arm (upstream #32930) has a mechanism proof and a 4.4-4.6× op-level win but **no numeric arm** | before anything is claimed about that launch's arithmetic | `TODO.md` |
| `TODO` **#445** — the qwen4exp PLE conv: op-level A/B of the folded kernel vs upstream's `im2col` form | a follow-up campaign (parked by D205) | `TODO.md` |
| `TODO` **#426** — `0301` retires at HOP-8 (D201), with a `FILE-SET-RETIREMENTS.tsv` row | **HOP-8** | `TODO.md` |
| `TODO` **#443** — `gate-arch-variants.sh` re-buy at the next major checkpoint | next major checkpoint | `TODO.md` |
| `TODO` **#442** — gate 47 builds the optional tree but never resolves it | next touch of gate 47 | `TODO.md` |
| **`1f2a5241f`** → block `0007`, **`f824199cb`** → block `0004`, **`5ca14aabb`** → block `0000`: DELIVERY code on the carry chain | **HOP-8, in the same pass** | LEDGER HOP-6/HOP-7 |
| `0301` retirement row in `patches/FILE-SET-RETIREMENTS.tsv` | HOP-8 | with D201 |
| D203's two-tree A/B | HOP-10 | `DECISIONS.md` D203 |
| r443's **tag** — unblocked (ladder green, `validate-set.sh` green, gate 47 green) but a release action | maintainer's call | `AGENTS.md` → Pushing policy |

---

## 6. State left behind (2026-12-06, end of the HOP-7 session)

| | |
|---|---|
| `~/llama.cpp` branch | `rebase-261206/carry` at **`c63741289`** (tree `e5fa872a`), working tree **clean**, no cherry-pick / merge / `hop-range` |
| `rebase-261206/up` | at **`c59af87cb`** — the re-cut's upstream point |
| other branches | `r443-chain` (r443 tip `90075cb0a`), `r443-src`, `r443-opt0100`, `r443-opt0101` |
| build | `~/llama.cpp/build-rocm` = tree `e5fa872a` (`all`); `~/llama-scratch` untouched (optional tree `f036207f`) |
| delivery repo | `release.json` = `v18-81a22ceb7-r443` (unchanged — no re-cut yet) |
| hop logs | `work/hop-8-coh4b.log`, `hop-8-kld.log`, `hop-8-fa.log`, `hop-8-ple-conv.log`, `hop-8-qwen4.log`; `hop-7/` — `coherence-4b-3gpu-final.log`, `prefill-logits-canonical-final.log`, `fa-opmatrix.log`, `gate-ple-conv-fixed.log` (+ the pre-fix `gate-ple-conv.log`, the load-break evidence), `gate-inkling-decode.log` (and `inkling/`), `coherence-9b-1gpu-{fingon,halo}.log`, `t3-multiset*.txt` |
| remote boxes | `fingon`/`halo` on **`hop7-check`** (`5ca14aabb`, tree `496f0abfd`) with **`build-rocm` built at this tree**; `rdna-boosts` untouched; `/tmp/hop7-carry.bundle` on both.  Nothing pushed to the fork |

**Traps this session paid for — do not re-pay them:**

* **A `supports_op` narrowing is a CAPABILITY change**: its oracle is a **model load**, not
  `test-backend-ops` (which builds its own tensors).  HOP-6's `3fcb10c06` made the Qwen4 PLE weight
  unplaceable and no ladder arm saw it until HOP-7's `gate-ple-conv` (`TODO` #449).
* **The plan can be wrong about T-6/T-4**: read the commit.  `8c447d583` added no `ggml_op` value;
  `a89559540` did not touch `ggml_op_can_inplace`.
* **Two kernels in one function need two block sizes when they were measured at different ones** — the
  Inkling `depth_mix` union.
* **`git patch-id --stable` reads "different" for clean carries**; **the T-3 multiset needs `90075cb0a`**;
  dedupe by text before believing a `comm` count.
* **`~/bin/build-llama-rocm` writes `build-rocm/bin`** and reconfigure-runs cmake each time (so a new
  `file(GLOB)` `.cu` is picked up); `test-backend-ops -o UNARY` matches nothing.
* **Start the `fingon` and `halo` builds in parallel.**

---

## 7. Session log of this campaign

| session | hops | outcome |
|---|---|---|
| 2026-12-06 | HOP-0 | campaign opened; baseline measured and guarded; HOP-1 staged |
| 2026-12-06 | (r443, not a hop) | the delivery re-cut at `90075cb0a`: the FA instance retirement + the `0101` fix + the `q4_1`/`q5_0` retirement; HOP-0 re-taken there |
| 2026-12-06 | (r443 debt, not a hop) | r443's owed 7-arm ladder run and green (coherence reference `1c5d32ac537d`); the ladder found the optional `0101` artifact UNRUNNABLE and it was re-cut; gate 47 PASS, `gate-mixed-kv.sh` 12/12 |
| 2026-12-06 | **HOP-1** | **21 commits carried, tree `1318610e`.** One conflict (`ggml-backend-reg.cpp`, HRX #32700) as a pure **union**; T-3 13/13 identical; guard PASS; coherence `1c5d32ac537d`; ladder 7/7 green. Tool fix: `hop.sh --continue`. |
| 2026-12-06 | **HOP-2** | **10 commits carried, tree `19e6d743f`.** 3 unions, **1 DECLINED (`7dca4a8da`, D205)**; T-3 20/24 identical, 0 delivery lines missing; guard PASS; ladder green; cross-arch `aa6691ba9089`. Findings: `TODO` #444, #445. 31 of 169. |
| 2026-12-06 | **HOP-3** | **13 commits carried, tree `07dd92378`.** 2 unions (`server-context.cpp`, `unary.cu`); guard PASS; ladder green — FA `7754/7754`, unary `281/281`, `gate-mmb-hc16` PASS on `halo`, cross-arch `aa6691ba9089`. Finding: **T-74** (a resolution dropped the HC16 block; the per-line check caught it). 44 of 169. |
| 2026-12-06 | **HOP-4** | **9 commits carried, tree `2cce521b5`.** 3 unions (the AMD WMMA guard keeps `DKQ > 576` and takes upstream's `ncols2 == 1` relaxation; the mask-less many-query MMA branch; upstream's Pascal DP4A mmvq row appended). Guard PASS; ladder green; the dispatch's op-level A/B reads 4.39× (hs=72) and 4.60× (hs=40). `TODO` #446 owed. 53 of 169. |
| 2026-12-06 | **HOP-5** | **13 commits carried, tree `4abad34d7`.** 3 resolved commits, **all union**, and one **delivery-wins constant** (`RPC_PROTO_PATCH_VERSION` 12). Guard PASS; T-3 51/62 identical, all 11 graded at 0; coherence `1c5d32ac537d`; prefill KLD `0.000000`/`100 %`; FA `7754/7754`; **width probe `RS=0` maxdiff 0**; MUL_MAT/ID/GET_ROWS matrices green; shlib 16/16; `gate-ckpt-reuse` PASS; cross-arch `aa6691ba9089`. #447 issued then RETRACTED. 66 of 169. |
| 2026-12-06 | **HOP-6** | **17 commits carried, tree `34294d7e`** — 4 commits / 7 hunks resolved, **all union**; the `fusion.cu` modify/delete ported. Guard PASS; T-3 56/69 identical with 10 named re-expressions; coherence `1c5d32ac537d`; prefill KLD `0.000000`; `SHORT_CONV` 82/82; shlib 16/16. **FA 7739/7754 → held open and FIXED** (`1f2a5241f` + `f824199cb`, #448) → **7754/7754**, `mask_heads=[248]` 44/44. cross-arch `aa6691ba9089`; **7/7 PASS on `34294d7e`. 83 of 169.** |
| 2026-12-06 | **HOP-7** | **19 commits carried, tree `496f0abfd`** — 2 conflicts, **both union** (Inkling `depth_mix` keeps upstream's VEC/192 fallback + the delivery's 256-thread preloading kernel; flat CONCAT keeps both kernels). 17 silent. Guard PASS; T-3 15/73 DIFFERS, only 6 named `inkling2.cu` re-expressions; coherence `1c5d32ac537d`; KLD `0.000000`/`100 %`; FA `7754/7754`; `gate-inkling-decode` PASS; cross-arch `aa6691ba9089`; faults clean. **Found a HOP-6 regression**: `3fcb10c06` (#33190) made the F16 `ple_conv1d.weight` unplaceable, so Qwen4 would not load; fixed on the carry chain as `5ca14aabb` (placement hint → `MUL_MAT`), `gate-ple-conv` PASS with HOP-2-identical texts. `TODO` #449. **7/7 PASS on `496f0abfd`. 102 of 169.** |
| 2026-12-06 | **HOP-8 (carried)** | **10 carried + `74e7f4465` skipped (already in the tree via `0301`), tree `e5fa872a`.**  The 3 `qwen4exp.cpp` hunks resolve to the delivery's adapted file (D201; `git diff :2:` empty).  Guard PASS with one D201-accounted phantom (the qwen4 jinja template is now upstream's).  T-3 0 new delivery-side misses; per-line 0 new.  Coherence `1c5d32ac537d`; KLD `0.000000`/`100 %`; FA `7754/7754`; `gate-ple-conv` PASS (HOP-2 texts); **Qwen4 loads and generates `791f304ef947`**; faults clean.  **The REQUIRED re-cut is NOT run — the hop is CARRIED, NOT CLOSED.** |
