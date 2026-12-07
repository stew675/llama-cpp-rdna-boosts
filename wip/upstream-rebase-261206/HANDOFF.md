# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this
file is stale — fix it before starting.

---

## 0. The one-line state

**HOP-1 through HOP-6 are CLOSED: 83 of 169 commits, tree `34294d7e`, every per-hop ladder green.  HOP-7
(`ee4671584..45b896262`, 19 commits) is the next action and it is CARRY-ONLY: the maintainer ruled on
2026-12-06 that the rest of the climb is carry-only through **HOP-8's REQUIRED re-cut**, so HOP-7's
`checkpoint` flag in `HOP-PLAN.md` is DECLINED (`WORKLOG.md` 261206.019).  `patches/` and `release.json` are
still r443; **the only cut left in this campaign is HOP-8**.**

---

## 1. Where the climb is

| | |
|---|---|
| **campaign** | `wip/upstream-rebase-261206/` — re-base onto the 2026-12-06 snapshot |
| **delivery release** | **`v18-81a22ceb7-r443`** (amended 2026-12-06, **still untagged**), base `81a22ceb7`, tip **`90075cb0a`**, tree **`947a2145`** |
| optional artifacts | `0100` unchanged; **`0101` re-cut** sha `0551cc12ae57…`, tree alone `88f28be5…`, cumulative `f036207f…` (`release.json.optional_tree`) |
| **last closed hop** | **HOP-6** — 17 commits + 2 delivery fixes; the BF16 `supports_op` gate, the short-conv `past_is_cell` fix, and the multi-head-mask FA skip (`TODO` #448, found and fixed here) |
| **hop in flight** | none — HOP-7 is staged |
| **next hop** | **HOP-7** (`ee4671584..45b896262`, 19 commits) — **CARRY-ONLY (ruling, `WORKLOG.md` 261206.019); do NOT cut the checkpoint** |
| **the only cut left** | **HOP-8** (`45b896262..c59af87cb`, required: `0301` retires, D201).  Nothing is rebuilt before it |
| **HOP-6 range** | `800ae7e23..ee4671584` (17 commits, rows 67-83) — **carried, DONE** |
| **carry tip / tree** | **`f824199cb`** / **`34294d7ed4fe120130bd92713fc0ea4c376f3501`** (17 upstream commits + 2 delivery fixes) |
| **upstream snapshot** | `8e821c729` — **pinned** (re-check `git -C ~/llama.cpp rev-parse origin/master`; if it moved, do **not** chase it, T-42) |
| **commits carried so far** | **83 of 169** |
| **coherence reference** | 4B Q8_0, 3 GPU `-sm tensor`, `--seed 42 --temp 0`, no `-lv` → **`sha=1c5d32ac537d`** (identical on 1 GPU; 9B 1-GPU cross-arch = `aa6691ba9089` on gfx1201/gfx1100/gfx1151) — **no hop has moved either** |

**Policy (the maintainer's direction, 2026-12-06): the gate ladder runs at the END OF EVERY HOP**
(`PROCEDURE.md` §5.1, `DECISIONS.md` D204).  Every PASS is recorded against the TREE with
`scripts/gate-evidence.sh record --tree <tree>`; `show --tree 34294d7e` lists HOP-6's seven PASS rows.

---

## 2. This session, in order

### Step 0 — preflight (2 minutes; do not skip)

```bash
cd ~/llama.cpp
git status                                     # MUST be clean, and no CHERRY_PICK_HEAD / MERGE_HEAD
git rev-parse --abbrev-ref HEAD                # must be rebase-261206/carry
git rev-parse HEAD                             # must be f824199cb
git rev-parse HEAD^{tree}                      # must be 34294d7ed4fe120130bd92713fc0ea4c376f3501
git rev-parse rebase-261206/up                 # must be ee4671584 (HOP-6's point; HOP-7's is 45b896262)
git -C ~/llama.cpp rev-parse origin/master     # must still be 8e821c729 (T-42)
```

`~/llama.cpp/build-rocm` is built from tree `34294d7e` (`all`, ROCm 10.2.0-gfx120X).  `~/llama-scratch`
is **untouched by this session**: clean at the cumulative optional tree `f036207f`, with
`build-rocm-optional` and `build-rocm-fa12` built.

### Step 0a — `TODO` #448 is CLOSED (recorded here so it is not re-litigated)

At HOP-6 the FA matrix read 7739/7754 and the hop was stopped to ask.  The maintainer's call (2026-12-06) was
to **fix it now**, and it is fixed on the carry chain as `f824199cb`:

* **defect**: `flash_attn_mask_to_KV_blocks` classified each (stream, tile, KQ group) from **one** head's mask
  (`s33` but never the head stride `s32`) and the kernel then left that group out for **every** head -- exact
  for a single mask head, wrong for a per-head mask (upstream #32217's Inkling 2 form);
* **fix**: `mask->ne[2] == 1` joins `kq_block_skip_packed` (the predicate `scan_mask` already used).  Every
  delivery model builds one mask head, so coherence (`1c5d32ac537d`) and the canonical KLD (`0.000000`) are
  unchanged; the FA matrix reads **7754/7754** and `-p "mask_heads=[248]"` **44/44**;
* **owed to the re-cut**: `f824199cb` (block `0004`) and `1f2a5241f` (the test-signature order, block `0007`)
  both fold in at HOP-8.

---

### Step 1 — carry HOP-7 (19 commits) — CARRY-ONLY, no cut

```bash
cd ~/llama.cpp
git branch -f rebase-261206/up 45b896262
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261206/tools/hop.sh ee4671584..45b896262
```

**Do not cut a re-cut here.**  The maintainer ruled (2026-12-06) that the climb is carry-only through HOP-8's
required cut, so HOP-7's `checkpoint` flag is declined (`WORKLOG.md` 261206.019): the `T-3` proof + the guard
already read the carry↔set drift at every hop.  Its heavy items: `8c447d583`
(**ggml internal ops** — append the delivery's enum values AFTER upstream's new block and re-read every
positional initialiser, T-6), `c1d374661` (the backend half), `8c447d583`'s neighbours `ff37ac728` (flat 1D
CONCAT — the PLE conv fold reads a CONCAT, `gate-ple-conv.sh`), `994cc45e3` (Inkling `depth_mix` float4 —
`gate-inkling-decode.sh`), `a89559540` (view init after the buft max_size split — `gate-glu-inplace.sh`).

### Step 2 — the guard, then the T-3 proof (mandatory, every hop)

```bash
cd ~/llama.cpp    # it shells out to git in the CWD
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261206/tools/preserve.py \
    --before ee4671584 f824199cb --after 45b896262 rebase-261206/carry
```

Hold the r443 baseline: **7 709 / 1 169 / 13 / 171 / 529**, exit 0, 0 LOST, 0 RENAMED.  **A `LOST` is a STOP.**  After the re-cut the guard's `--after` point is the re-cut tree; the counts must still read the same.

**The T-3 check must measure the delivery set, not the previous carry tip** (`PROCEDURE.md` §3.3).  Measure
the delivery's own `+`/`-` multiset from the **r443 tip `90075cb0a`** with `base=81a22ceb7`, `up=<hop last>`,
and grade every `DIFFERS` by the count of delivery-side (`<`) lines — 0 is a ledger sentence, anything above 0
stops the hop.

> **The per-line presence check is not optional** (`TRAPS.md` T-74).  HOP-3 lost a whole HC16 producer-slot
> block inside a hunk that was adding upstream's dispatch condition, and nothing but the per-line check saw it.
> Run it **per file, before `git add`**.  There is no shipped tool for it; write this one to `/tmp/delivery-lines.py`
> once per session (it is 20 lines) and call it with the hop's `git diff --name-only` list:
>
> ```python
> #!/usr/bin/env python3
> # usage: delivery-lines.py FILE...   -- every line the DELIVERY adds to FILE must still be present verbatim
> import subprocess, sys
> BASE, SETREF = "81a22ceb7", "90075cb0a"          # the fork point and the delivery set's tip (release.json.tip)
> for f in sys.argv[1:]:
>     d = subprocess.run(["git","diff",BASE,SETREF,"--",f],capture_output=True,text=True).stdout
>     if not d.strip():
>         print(f"NONE {f}"); continue
>     adds = [l[1:] for l in d.splitlines() if l.startswith('+') and not l.startswith('+++')]
>     cur  = set(open(f, encoding='utf-8', errors='replace').read().splitlines())
>     miss = [l for l in adds if l not in cur]
>     print(f"{'OK  ' if not miss else 'MISS'} {f}  ({len(miss)}/{len(adds)} delivery + lines missing)")
>     for l in miss: print("      -", l[:160])
> ```
>
> Every `MISS` line must be accounted for **by name** (a signature re-expressed to carry upstream's new
> parameter, a line upstream itself rewrote); a `0/` count is the only clean verdict.

> **`git patch-id --stable` is NOT a resolution test** (T-72).  Diff the `^[+-][^+-]` content instead.

### Step 3 — build and coherence

`cd ~/llama.cpp && ~/bin/build-llama-rocm` (the `all` profile — the bin path is **`build-rocm/bin`**, not
`build/bin`), then the 4B 3-GPU arm hashed with `scripts/extract-generated.py`: it must read
**`1c5d32ac537d`**, or `MOVED` plus the gate that sanctioned it.

### Step 4 — the hop's own ladder (`PROCEDURE.md` §5.1)

Always: coherence, `gate-prefill-logits.sh` (canonical point, **existing** base, never `--record`),
`test-backend-ops -o FLASH_ATTN_EXT` (13 min; skip it **only** with the proof that no `ggml-cuda` file differs
from the tree it last ran on), `check-gpu-faults.sh`, plus the gates `AGENTS.md` names for what the hop touched.

**HOP-7's own arms, named in advance:** a `ggml.h`/`ggml.c` internal-op commit needs every positional
initialiser re-read (T-6) plus `gate-glu-inplace.sh` if `ggml_op_can_inplace` moves; `ff37ac728` (flat CONCAT) →
`gate-ple-conv.sh`; `994cc45e3` (Inkling `depth_mix` float4) → `gate-inkling-decode.sh`, which is the gate that
also wants `halo` for its census arms.

**Two lessons from HOP-6, do not re-learn them:**

* **A test-only "drift" is not a non-issue.**  A signature whose extra parameters were inserted *ahead* of
  upstream's silently re-binds `bool`/`int64_t` arguments and can hide a real defect for months (HOP-6: 195
  `mask_heads>1` FA cases were one degenerate pair).  When a resolution touches a test's signature, count the
  call sites and re-read each one — `git grep` for the constructor and a 30-line python comma counter is enough.
* **An upstream assert can abort a whole matrix at graph build** and it looks like a harness crash, not a test
  failure.  `c17655bce` added `q->nb[1] % 16 == 0`; the abort appeared in `test_flash_attn_ext::build_graph`
  and the first symptom was "`-o SHORT_CONV` aborted after 82 green cases".

`gate-fused-probe-splits.sh` stays `REPORTED` (fixture ladder red for `TODO` #444) and needs `NGPU=3` here;
run it only when the hop actually changes a probe decision.

### Step 5 — record and stop cleanly

`PROCEDURE.md` §7: `gate-evidence.sh record` rows → LEDGER row → rewrite this file → `DECISIONS.md` for an
open row → `TODO.md` for anything owed → `WORKLOG.md` entry (today's number + 1) → commit and push the
delivery repo → `~/llama.cpp` clean, no cherry-pick/merge.

---

## 3. What the hops established (do not re-derive)

### HOP-6 (the BF16 gate, the conv fix, and the multi-head-mask FA skip)

* **`TODO` #427's named instrument does not exist.**  `ggml_cuda_try_fuse_short_conv` has **no trace hook**, and
  `GGML_CUDA_CONV_DEBUG` belongs to the GDN conv folds -- so "`GGML_CUDA_FUSE_TRACE` must show the fold firing"
  cannot be done.  What works and is stronger: `test-backend-ops -o SHORT_CONV`, whose `test_short_conv` cases
  carry `fusion_test_nodes()` (a declining matcher FAILS the arm) **and** the `in_place=1` "past read in place
  from the state cell" shapes.  **82/82** per device.  Use that for #33504's class from now on.
* **The BF16 `supports_op` gate (#33190) disables nothing in the delivery, and the reason is checkable**: every
  narrowed op's kernel already asserts the type it now demands, and the one BF16 kernel (`RMS_NORM`) stays
  permitted.  The delivery's BF16 arithmetic is in hc/MMB kernel *choices*, not in these ops.  A check of this
  shape is "read the kernel's own assert", not a text arm (T-65).
* **The fully-masked-group FA bitmap is per-HEAD-blind**: it is classified from mask head 0 and applied to all of
  them, so it is only valid for `mask->ne[2] == 1` (fixed at `f824199cb`).  Any future change to
  `flash_attn_mask_to_KV_blocks`, to `kq_block_skip_packed`, or to a model that builds a per-head mask, owes
  `test-backend-ops -o FLASH_ATTN_EXT -p "mask_heads=[248]"` (44 cases, all must pass).
* **A test's positional arguments are part of the binding contract.**  The delivery had inserted its `derived`
  trio ahead of upstream's `q_head_padding`/`mask_heads`/`mask_padded`; `bool`↔`int64_t` convert silently, so
  195 cases ran as one degenerate pair and upstream's new `…, 0, 3` cases mis-set `q_head_padding` -- which,
  with #33172's new `q->nb[1] % 16 == 0` assert, **aborted the entire FA matrix at graph build**.  Fixed at
  `1f2a5241f`; both this and the bitmap fix are owed to the HOP-8 re-cut (blocks `0007` and `0004`).
* **An upstream assert can abort a matrix at graph build** and reads as a harness crash, not a test failure:
  the first symptom was "`-o SHORT_CONV` aborted after 82 green cases".
* **`git diff --name-only` + the per-line delivery-`+` check is the T-74 instrument**; a `comm` over a
  non-unique sort will report 38 "missing" lines where the real count is 2 (dedupe by text, then look each one
  up in the file).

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
* **The #33383 `supports_op` narrowing is safe for the delivery** because `ggml_cuda_op_xielu` /
  `ggml_cuda_op_leaky_relu` assert contiguity in both trees, and the delivery's strided-unary set is a different
  op list.  Check that shape of argument again at HOP-6's `3fcb10c06`, which is the same class **without** that
  reassurance.
* **`gate-ckpt-reuse.sh` needs a matching draft**: `draft-mtp` on the DFlash2 GGUF fails to load ("model doesn't
  contain MTP layers") — pass `SPEC_TYPE=draft-dflash2`.  With it, the gate reaches the resumed-checkpoint replay
  path that #33373 changed.
* **`check-offline-tests.sh` measures the release set, not a carry tree** — it clones `release.json.base` and
  applies `patches/`, so during the climb it is **not owed** until the re-cut.

### HOP-4 (the FA dispatch spine)

* **Upstream #32930's mask-less MMA dispatch is IN and measured, not assumed.**  A mask-less op
  (`!mask && head <= 256 && n_q >= 128`) now takes the AMD WMMA kernel's wide `(ncols1 = 64, ncols2 = 1)`
  launch.  The kernel guard keeps the delivery's `DKQ > 576` head cap and takes upstream's removal of
  `ncols2 == 1`; the chooser branch sits **after** the delivery's band-WMMA and spec-verify rules, so the
  decode/verify-band precedence (the GREEDY-PURITY band invariant) is untouched, and it honours the delivery's
  `GGML_CUDA_FA_WMMA_256` escape hatch.  Op-level A/B on gfx1201 (f16, `kv = nq = 5776`, mask-less):
  **hs=72 4306 µs vs 18906 µs tile (4.39×)**, **hs=40 2947 vs 13567 (4.60×)**; the branch also fires on
  gfx1100 and gfx1151.  `work/hop-4/fa-vision-dispatch-ab.txt`.
* **A mask-less FA shape has NO numeric oracle on this fleet** (`TODO` #446): `test-backend-ops perf` runs the
  vision shapes but `MODE_PERF` validates nothing, the correctness table's mask-less cases stop at `nb=65`, and
  there is no vision encoder GGUF here.  Do not close that row on a timing A/B.
* **The `test-backend-ops` console line for a case is `vars()`, not the constructor** — `-p` filters on it, and
  `-o UNARY` matches nothing (the unary ops are their own op names).
* **Upstream's Pascal DP4A mmvq row is `MMVQ_PARAMETERS_PASCAL_DP4A`, APPENDED** to the delivery's
  `mmvq_parameter_table_id` in `mmvq.cuh` (never inserted after `GENERIC`: T-6 says never shift a value); its
  host selector lives in `mmvq.cuh` (where the delivery moved that surface) and its `calc_*` rows in `mmvq.cu`.
  Inert on AMD (`GGML_CUDA_CC_IS_NVIDIA`-gated).

### HOP-2 / HOP-3

* **Upstream #33322's dst strides and the delivery's HC16 producer slot both live in `unary.cu`'s strided
  kernel.**  The union keeps upstream's `nb0..nb3` threading AND `dst16`/`store_f32`, with upstream's
  `src && dst contiguous` dispatch.  The oracle is `gate-mmb-hc16.sh` **on gfx1151 only** (`halo`); it
  refused nothing, and read default == `MMB_HC16=1` with the fault arm still corrupting.  Any future touch of
  that kernel owes that gate on `halo`, plus `test-backend-ops -o` the ten unary ops (281/281 per backend).
* **Upstream #33427's kv_rows f16-conversion change is text-neutral** on the rows arm: all seven
  `--kv-unified` arm texts are byte-identical to HOP-2's.  The rows form is still OFF by default.
* **A resolution can silently drop a delivery block that shares the hunk with upstream's addition**
  (`TRAPS.md` T-74, the HC16 block at HOP-3).  The per-line delivery-`+` presence check is the only
  instrument that sees it; run it per file before `git add`.
* **`check-gen-docs.sh` reads `ok` with upstream's `repetition_penalty` alias** (`c82b79886`): the alias
  changes no generated doc, so no block owes a regeneration for it.  Re-run the check after any further
  `common/arg.cpp` option change.
* **`7dca4a8da` (#33380) is DECLINED (D205): the delivery's PLE conv graph stands.**  Upstream's
  `im2col`+`MUL_MAT` form is not the shape `ple_conv_check()` matches, so carrying it would kill the r441
  fold on qwen4exp.  The commit is on the chain as an **empty commit with a `Declined-by:` paragraph** —
  that is deliberate, not a missed pick.  The hybrid-vs-retire question is `TODO` #445 and needs an
  **op-level** A/B, never a text arm.
* **The `kv_rows` vec capability (#32520) is in, OFF by default.**  The delivery's `mma_rows` gate is the
  precondition upstream's own NVIDIA gate provided; the delivery's `return` line is kept byte-for-byte.  On
  this box f16 → `MMA_F16`, bf16/q8_0 → `VEC`, and the same on gfx1100/gfx1151.  **Do not re-enable the
  rows form**: `INVARIANTS.md` r359 stands until someone measures it again.
* **`test-llama-archs` fixture aborts are pre-existing** (`TODO` #444): `ggml_cuda_pool_vmm::free` ←
  `bf16_src1_buf_del` ← `ggml_cuda_mul_mat_id`, cleared by `GGML_CUDA_BF16_SRC1_CACHE=0`, identical on the
  HOP-1 tree.  Until it is fixed, `gate-fused-probe-splits.sh`'s fixture ladder cannot be green here.
* **`gate-fused-probe-splits.sh` needs `NGPU=3` on this box** for a model that does not fit one 32 GiB card.
* **T-3 must be measured against `90075cb0a`** (the delivery set), not the previous carry tip; and
  **`patch-id` is not a resolution test** (index lines/offsets).
* **Bundle transport still works**: `git bundle create … carry --not 90075cb0a` is 781 KB for the 83-commit
  carry; `fingon`/`halo` fetch it as `hop<N>-check` and stay on the r441 `rdna-boosts` branch.  Never push to
  the fork outside a release.

---

## 4. Open decisions (blocking)

**None.**  D205 was decided at HOP-2 (decline).  D201–D204 stand.  The one judgement call this session made —
`RPC_PROTO_PATCH_VERSION` kept at `12` — is the standing direction ("the delivery's behaviour wins"), recorded
in the LEDGER rather than as a new row: it changes nothing about what ships.

**The one plan question this campaign had is now CLOSED**: HOP-7's `checkpoint` flag is DECLINED and the rest
of the climb is carry-only through HOP-8's required cut (the maintainer's ruling, 2026-12-06, `WORKLOG.md`
261206.019; `HOP-PLAN.md`'s HOP-7 section carries the same note).  Nothing else is open.

---

## 5. Owed, not blocking

| what | when | where |
|---|---|---|
| `TODO` **#444** — the `test-llama-archs` fixture abort (r414 LIFO class, second site); costs `gate-fused-probe-splits.sh` its fixture ladder, which is why that gate is recorded `REPORTED` | before any release that needs that gate green | `TODO.md` |
| `TODO` **#446** — the mask-less many-query FA arm (upstream #32930) has a mechanism proof and a 4.4-4.6× op-level win but **no numeric arm** | before anything is claimed about that launch's arithmetic | `TODO.md` |
| `TODO` **#445** — the qwen4exp PLE conv: op-level A/B of the folded kernel vs upstream's `im2col` form | a follow-up campaign (parked by D205) | `TODO.md` |
| `TODO` **#443** — `gate-arch-variants.sh` re-buy at the next major checkpoint | next major checkpoint | `TODO.md` |
| `TODO` **#442** — gate 47 builds the optional tree but never resolves it | next touch of gate 47 | `TODO.md` |
| **`1f2a5241f`** (FA test parameter order) → block `0007`, and **`f824199cb`** (the mask-head bitmap gate, `TODO` #448) → block `0004`: both are DELIVERY code on the carry chain, so a re-cut that rebuilds the set from `patches/` without them loses a test binding and a correctness fix | **HOP-8, in the same pass** | LEDGER HOP-6, `WORKLOG.md` 261206.019 |
| `0301` retirement row in `patches/FILE-SET-RETIREMENTS.tsv` | HOP-8 | with D201 |
| D203's two-tree A/B | HOP-10 | `DECISIONS.md` D203 |
| r443's **tag** — unblocked (ladder green, `validate-set.sh` green, gate 47 green) but a release action | maintainer's call | `AGENTS.md` → Pushing policy |

---

## 6. State left behind (2026-12-06, end of the HOP-6 session)

| | |
|---|---|
| `~/llama.cpp` branch | `rebase-261206/carry` at **`f824199cb`** (tree `34294d7e`), working tree **clean**, no cherry-pick / merge / `hop-range` |
| `rebase-261206/up` | at **`ee4671584`** — HOP-7's start; **move it to `45b896262` for HOP-7** |
| other branches | `r443-chain` (r443 tip `90075cb0a`), `r443-src`, `r443-opt0100`, `r443-opt0101` |
| build | `~/llama.cpp/build-rocm` = tree `34294d7e` (`all`); `~/llama-scratch` untouched (optional tree `f036207f`) |
| delivery repo | `release.json` = `v18-81a22ceb7-r443` (unchanged — no re-cut yet) |
| hop logs | `work/hop-6/` — coherence (before/after the #448 fix), the two prefill-KLD arms, `fa-opmatrix-summary.txt` (7754/7754 after), `fa-maskheads-448.log` (44/44), `opmatrix-SHORT_CONV.log`, `coherence-9b-1gpu-{fingon,halo}.log`.  Full consoles: `/tmp/hop6-fa-opmatrix.log`, `/tmp/hop6-fa-full.log` |
| remote boxes | `fingon`/`halo` on **`hop6-check`** (`f824199cb`, tree `34294d7e`) with **`build-rocm` built at this tree**; `rdna-boosts` (r441) untouched; `/tmp/hop6-carry.bundle` on both (781 KB).  Nothing pushed to the fork |

**Traps this session paid for — do not re-pay them:**

* **A test signature that inserts its parameters ahead of upstream's silently re-binds positional arguments**
  and can hide a real defect for months (HOP-6: 195 `mask_heads>1` FA cases were one degenerate pair, and
  upstream's new cases tripped a graph-build assert).  Count the call sites; re-read each one.
* **An upstream assert can abort a matrix at graph build** — it reads as a harness crash, not a test failure.
* **`ggml_cuda_try_fuse_short_conv` has NO trace hook**: `TODO` #427's census does not exist; use
  `test-backend-ops -o SHORT_CONV` (its cases assert the fusion ran).
* **The FA fully-masked-group bitmap is single-mask-head only** (`f824199cb`); re-check
  `-p "mask_heads=[248]"` on any touch of it.
* **`fusion.cu` stays a modify/delete** (T-60) — port into `ggml-cuda-try-fuse.cu`, keep the deletion,
  `git rm --cached` stages it once git re-creates the file.
* **`git patch-id --stable` reads "different" for clean carries**; **the T-3 multiset needs `90075cb0a`**;
  dedupe by text before believing a `comm` count.
* **`gate-fused-probe-splits.sh` at `NGPU=1` OOMs**; its fixture ladder is red for `TODO` #444 (`REPORTED`).
* **`~/bin/build-llama-rocm` writes `build-rocm/bin`**; `test-backend-ops -o UNARY` matches nothing.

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
| 2026-12-06 | **HOP-4** | **9 commits carried, tree `2cce521b5`.** 3 unions (the AMD WMMA guard keeps `DKQ > 576` and takes upstream's `ncols2 == 1` relaxation; the mask-less many-query MMA branch; upstream's Pascal DP4A mmvq row appended). Guard PASS; ladder green; the dispatch's op-level A/B reads 4.39× (hs=72) and 4.60× (hs=40). `TODO` #446 owed. Re-cut deferred to HOP-8 by ruling. 53 of 169. |
| 2026-12-06 | **HOP-5** | **13 commits carried, tree `4abad34d7`.** 3 resolved commits, **all union** (the decision-model API rename + the delivery's `nextn_from` beside it; the NVFP4 few-row `dst` argument through the delivery's MMQ block and `fusion.cu`'s deletion; the `GGML_CUDA_RESTRICT` move) and one **delivery-wins constant** (`RPC_PROTO_PATCH_VERSION` 12). Guard PASS at the r443 counts; §3.3 13/13 carried (11 content-identical, the 2 resolved differ); T-3 51/62 identical, all 11 graded at 0; coherence `1c5d32ac537d`; prefill KLD `0.000000`/`100 %`; FA `7754/7754`; **width probe `RS=0` maxdiff 0** at P=32/1024/4096 + the 256-cell boundary; MUL_MAT `2966/2966`, MUL_MAT_ID `1099/1099`, GET_ROWS `263/263`, XIELU/LEAKY_RELU green; `check-shlib-symbols` 16/16; `gate-ckpt-reuse` PASS with a DFlash2 draft; cross-arch `aa6691ba9089`; faults clean. Findings: the NVFP4 rows are unreachable on gfx1201 (recorded); **#447 (an RPC-coverage arm) was issued and retracted the same day** — RPC is upstream's code verbatim and the delivery diverges only in `RPC_PROTO_PATCH_VERSION`, so its coverage is not a delivery obligation (`WORKLOG.md` 261206.016). 66 of 169. |
| 2026-12-06 | **HOP-6** | **17 commits carried, tree `09e08ab51`** — 4 commits / 7 hunks resolved, **all union** (the BF16 `supports_op` gate with the delivery's `KV_POOL`/`QSA`/`INDEXER` cases kept and its `CROSS_ENTROPY` labels moved by upstream into the F32 group; the `fusion.cu` modify/delete ported into `ggml-cuda-try-fuse.cu`; `pos_invariant` appended after the delivery's `lazy_buf_size` with the caller naming the slot; the two vulkan kv-rows shaders unioned with the delivery's `any_mask`/dead-column rules). Guard PASS at the r443 counts; T-3 56/69 identical with 10 named re-expressions; coherence `1c5d32ac537d`; prefill KLD `0.000000`/`100 %`; `SHORT_CONV` **82/82** (the `in_place=1` cases are #33504's oracle); shlib 16/16; faults clean. **FA matrix 7739/7754 → held open and then FIXED on the maintainer's call**: the test-signature fix (`1f2a5241f`) surfaced a pre-existing `mask_heads>1` prefill defect -- the fully-masked-group bitmap is built from one mask head and applied to all (`f824199cb`, `mask->ne[2] == 1` now gates the skip) -- after which the FA matrix reads **7754/7754**, `mask_heads=[248]` 44/44, coherence `1c5d32ac537d` and KLD `0.000000` unchanged, cross-arch `aa6691ba9089`, faults clean. **7/7 PASS on tree `34294d7e`. 83 of 169.** |
