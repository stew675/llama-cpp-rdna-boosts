# Block 0000 at the new base — the eight conflicted files, decided

`git am -3` of `patches/0000-*.patch` onto `81a22ceb7` conflicts in eight files.  The oracle is the carry tree
(`3f8f8aa25` at the time of this note).  Decisions, ready to apply:

| file | blocks that touch it | resolution |
|---|---|---|
| `ggml/cmake/common.cmake` | 0000 | **take the oracle whole** (single-block file) |
| `ggml/src/ggml-sycl/ggml-sycl.cpp` | 0000 | **take the oracle whole** |
| `tests/test-alloc.cpp` | 0000 | **take the oracle whole** |
| `tools/server/server-slot-sched.cpp` | 0000, 0016 | **keep the current side**: upstream at the new base already defines `server_prompt_cache::load`, so the patch's copy is a duplicate (the same function with `states.end()`); T has exactly one |
| `ggml/src/ggml.c` | 0000, 0003, 0007, 0012 | **keep the current side** — see the SPLIT-DEFINITION finding below |
| `ggml/include/ggml.h` | 0000, 0003, 0007, 0012 | **oracle region**: upstream renamed the sinks/bias API (`set_sinks`/`set_bias`/`bias_is_indexed`), so the block's additions (the `fa_tensor_parallel` hint, the derived-mask slots, the qsa/kv_pool/indexer declarations) sit after upstream's text.  Anchors: `GGML_DEPRECATED(GGML_API void ggml_flash_attn_ext_add_sinks(` … `\n    // TODO: needs to be adapted to ggml_flash_attn_ext\n` |
| `ggml/src/ggml-backend.cpp` | 0000, 0001, 0003, 0007, 0008, 0012, 0016 | eight regions: (1) `#include <string>` -> oracle; (2) the four `graph_optimize` designated initialisers -> oracle; (3) `struct ggml_backend_sched_copy_state` + the copy helper -> oracle **minus later lines**; (4) the `hhv_tensor_requires_*`/`prev_ids` region -> oracle minus later; (5) the `return false;` + "wait for the split backend" block -> oracle; (6) the ~240-line pipeline/in-place copy helper -> oracle minus later (drops `0012`'s and `0016`'s comment lines that sit inside it); (7) `ggml_backend_sched_copy_input(..., st)` at the call site -> oracle (the 4-arg form is the delivery's); (8) the `GGML_SCHED_EVENTS` block -> **keep the current side**: that arm is RETIRED (the oracle has neither `sched_events` nor `GGML_SCHED_EVENTS`; it is one of the `FILE-SET-RETIREMENTS.tsv` rows this re-cut carries) |
| `ggml/src/ggml-backend-meta.cpp` | 0000, 0003, 0006, 0007, 0008, 0011, 0012, 0016, 0300 | not yet probed (block 0000's six regions; the file is also the one `0300` edits, so its runs must be judged per block, not per file) |

## The SPLIT-DEFINITION finding (blocks 0000 / 0007)

`ggml/src/ggml.c`: block **0000** adds the comment, the parameter list and the **body** of
`ggml_flash_attn_ext_add_kq_derived`; block **0007** adds its **signature line**.  So block 0000's own tree is not a
compilable translation unit, and nothing sees it (no per-block build since r332; `check-block-closure.py` reads
symbols, not a definition's head).  It is `TRAPS.md` T-2's class, shipped in the r385 patch file.

**The repair:** block 0000 keeps nothing here and block 0007 carries the whole function (signature + body + comment),
taken from the oracle.  The final tree does not move; the block-0000 tree becomes compilable, and the closure property
is unchanged.

## The mechanism that works (for the rest of the blocks)

* `resolve_single.py` — a file touched by exactly ONE block is resolved by `git checkout <oracle> -- <file>`
  (PROCEDURE §3's "trim it back" made mechanical, using `recut-tools/blockidx.json`).
* `resolve_delta.py` — diff3 conflicts carry the patch's own pre-image, so the delivery's delta is replayable.
* `splice2.py` — splice the oracle's text into a region, anchored on the working file's own context, then **drop the
  lines later blocks add** (`patches/<block>-*.patch`'s `+` lines for that file) so a later layer's content is not
  pre-applied.  Its anchor search is the weak part: when the surrounding context is not unique in the oracle it refuses
  (a good failure), and the big regions then need an explicit anchor pair — which is what the table above supplies.
* Verify every file with `git diff --no-index <file> <(git show <oracle>:<file>)`: the residual must be **exactly** the
  later blocks' content.  Any missing delivery line is a hunk this block owns and the resolution lost.

---

# The rebuilt chain, and what is left (session 12, second pass)

`recut-tools/rebuild_chain.py` builds the 19 commits from the oracle's per-layer states instead of resolving
conflicts: **state after block N (file F) = oracle(F) minus every line blocks N+1..19 add**, with three
corrections the probe found and this file records:

1. **A file the oracle does not have cannot belong to a layer** -- stale generator output is not resurrected
   (the r385 chain carries instance TUs the current generator does not emit; the carry tree's own generator run is
   idempotent, so the carry set is the truth and the r385 set is stale).
2. **1845 FA instance TUs the patch set never carried** (`ggml/src/ggml-cuda/template-instances/`): present in the
   carry tree, absent from the base and from every patch.  `generate_cu_files.py` run in the carry tree reproduces
   them exactly (0 changes), i.e. they are the *current code's intended set* and the r385 patch set simply predates
   them.  They are block `0004`'s layer (the FA family owns tile/mma/band instances).
3. **A file a block deletes** is removed at that block (upstream's `fusion.cu`/`fusion.cuh` -- T-45 -- are the
   standing case).

**Result:** the chain builds to tree `642e1205b`, which differs from the oracle (`ed8163a38`) in **19 files**, and
every one of them is "content that no patch carries" -- the list the re-cut must still place:

| file | what is left |
|---|---|
| `ggml/src/ggml-cuda/mmq-few.cu` | `mmq_few_use_wmma()` (D112's fixup) -- the brief's "place it in block 0007".  Absent from the chain (T has it) |
| `ggml/src/ggml-cuda/fusion.cu`, `fusion.cuh` | 2606 lines the chain still HAS and the oracle does not: the deletion at block 0011 did not take in the rebuild (T-45's standing obligation) |
| `ggml/src/ggml-cuda/gated_delta_net_chunked_bf16_gfx11.cu`, `ggml-cuda-moe-cache-hooks.cu` | one line each, carry-only content absorbed by the wrong block |
| `ggml/src/ggml-musa/CMakeLists.txt`, `scripts/hip/gcn-cdna-metrics.py` | the `A262` metrics union (22 lines) and a MUSA list: carry-only content no patch carries |
| 13 x `template-instances/fattn-tile-instance-f16-f16-dkq*.cu` | files the chain creates that neither the oracle nor any patch has (stale r385 generator output) -- must not be created |

**Also fixed on `carry` this session:** four `gpucore.*.gpu` dumps (1.78 GB) that the `A204` fixup staged with
`git add -A` (T-12).  `carry` = `de6e56f62`, tree **`ed8163a38`**, build 13069, shlib 29/29.

**Also still owed (from the brief):** the `A242` warp-reduction arm's placement in `common.cuh` -- state-of-the-art
`rebuild_chain.py` absorbs such carry-only content into the FIRST block that touches the file (block `0000`), which
is the wrong layer; it must be block `0001`.  Check `git log --oneline -- ggml/src/ggml-cuda/common.cuh` on the
rebuilt chain and `git diff ed8163a38 HEAD -- ggml/src/ggml-cuda/common.cuh` (empty today = absorbed, not missing).
