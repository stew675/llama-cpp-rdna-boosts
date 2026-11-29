# SEAMS — how a delivery block touches an upstream file

The target design is not new. The delivery invented it, wrote down its rationale, and then applied it in
exactly one area. `ggml/src/ggml-cuda/mmvq-rdna.cuh` (added long before this campaign):

> *"These helpers own the delivery's RDNA policy only; each returns 0 when the table_id/type is not ours, so
> mmvq.cu can call them at the top of its upstream-derived selector and otherwise leave upstream's own logic
> untouched. That keeps our rebase surface to a single call line instead of a rewrite of
> calc_nwarps()/calc_rows_per_block()."*
>
> — and, on why the *shape* matters: *"it is included after the enum so that the RDNA policy can name the
> table ids"*, *"Pass the same value to the launch dims and the kernel (a host/kernel mismatch here launched 1
> warp for an 8-warp kernel)"*.

This file generalises that contract to the whole delivery.

---

## 1. The contract

A **seam** is the complete set of places where a delivery block touches a file it does not own. A conforming
seam has four properties:

1. **Policy in delivery-owned code.** The block's logic lives in a delivery TU/header. The upstream file
   contains no delivery algorithm.
2. **"Not ours" is expressible.** Every seam entry point can decline, so upstream's own path still runs. The
   canonical return is `0`/`false` = *not a configuration I own*, never "assert" and never "always
   intercept". (`mmvq_rdna_nwarps()` returns 0 for a table id it does not own; that is the model.)
3. **Small and greppable.** The seam at an upstream function is **one call line** in the overwhelming
   majority of cases; where a signature must widen, the widening is *additive with defaults* so upstream's
   own call sites are untouched.
4. **Anchored.** Each seam line has a documented anchor (the exact upstream line it follows), so a re-base is
   "re-place N anchor lines", not "re-resolve a region". `SEAMS.md` §4 is the list; the closure checker
   verifies the anchors still exist.

## 2. What a seam may NOT be

Measured, from the r383 campaign — each of these cost a session:

| anti-pattern | what it cost | the rule |
|---|---|---|
| **A second dispatcher.** The delivery owned `ggml-cuda-try-fuse.cu`; upstream owned `fusion.cu`; both defined `ggml_cuda_try_fuse`. | R08: a 2301-line conflict region, and a decision (D2) that had to go to the maintainer. | exactly one owner of any upstream function. See §3. |
| **A relocation inside the delivery.** Arms authored in `ggml-cuda.cu` (block 08), moved to `ggml-cuda-try-fuse.cu` (block 10), moved again by upstream to `fusion.cu`. | R08's entire port: 508 of 652 lines of block 08's delta were *placement*. | a seam never moves; only the anchor line does. |
| **Taking a side wholesale.** "take ours"/"take theirs" on a region. | R08 dropped the delivery's explicit-scale family (restored after the maintainer's correction); R09 dropped the DPP-XOR `float`/`float2` arms while git itself had kept them for `int`. | enumerate the differing lines; classify union / delivery-wins (reason) / upstream-superset (proof). |
| **Widening a signature's meaning.** `should_fuse_mul_mat` gained `ffn_up_bias/ffn_gate_bias` before `ffn_up_scale/ffn_gate_scale` between blocks 08 and 09. | a 5-argument call would silently mean five different things. | parameter order is part of the seam contract; add at the **end**, always with defaults. |
| **Inserting a struct field in the middle.** `moe_cache_in_place` added to `ggml_backend_i`. | every positional initialiser in every backend shifted (caught at R09 by three type errors). | new iface slots go at the **end** of the struct; if order matters, the initialisers move to designated form in the same block. |
| **Dropping a definition behind a surviving call site.** `git merge-file` silently lost `should_fuse_mul_q8_1`, `find_mul_q8_1_matmul`, `topk_moe_fusion_disabled`. | build errors at R08 (lucky), and a *possible* silent loss if the symbol had had another definition. | grep every moved symbol by name after any text-level merge. |
| **A `#define` nobody owns.** `GGML_SCHED_STAGE_SLOTS` sizes three arrays and is defined by no patch. | R09 could not build; the value had to be inferred from a comment ("default 8"). | every `#define` is owned by exactly one layer and asserted by the closure checker. |

## 3. The dispatcher seam (the one that matters most)

Upstream has **one** dispatcher: `ggml_cuda_try_fuse()` in `fusion.cu`, plus `ggml_cuda_can_fuse()`,
`ggml_cuda_fusion_add_alloc_deps()` and a family of `ggml_cuda_should_fuse_*` matchers. Upstream has moved
this code once already (`ggml-cuda.cu` → `fusion.cu`) and will move it again.

**The seam:**

```cuda
// in upstream's ggml_cuda_try_fuse(), immediately after the entry line, at a documented anchor:
    if (int n = ggml_cuda_fusion_ext_try(cuda_ctx, cgraph, i)) {   // delivery-owned, returns 0 = not ours
        return n;
    }
```

* `ggml_cuda_fusion_ext_try()` lives in **one** delivery TU (`fusion-ext.cu`) and dispatches to the
  delivery's arms — the budget/band/Q8_1 arms, the GDN chain arms, the MoE arms, the hc arms, the TQ arms.
* Each arm is a `static int ggml_cuda_fx_<name>(...)` returning nodes-skipped, exactly upstream's idiom, so a
  reader of `fusion.cu` sees one unfamiliar line, not a second dispatcher.
* The alloc-dep rules the delivery needs (the three arm-specific ones measured at R08: `ple_conv`/
  `gdn_conv` concat, `norm_gated`) are registered through the **same** extension:
  `ggml_cuda_fusion_ext_add_alloc_deps(...)` called from one anchor in
  `ggml_cuda_fusion_add_alloc_deps()`.
* **Ordering is a seam property.** Upstream's arms keep upstream's order; the delivery's one call sits at a
  fixed anchor, so the *relative* priority of delivery-vs-upstream arms is stable across re-bases instead of
  being re-decided at every merge.

**Why not "extend upstream's matchers in place"?** Because that is precisely how the delivery ended up with
three placements of the same code. A single extension point is the only form that survives upstream moving
the file.

## 4. The anchor list — **generated and checked (T3, 2026-11-29)**

The complete list is **`INVENTORY-tools/SEAMS-ANCHORS.tsv`**, generated from the measurement by
**`INVENTORY-tools/seam-anchors.py`** and re-verified on demand:

```bash
python3 INVENTORY-tools/seam-anchors.py --tree ~/llama-restructure          # (re)generate
python3 INVENTORY-tools/seam-anchors.py --check ~/llama-restructure         # 58/58 in place, exit 0
```

**58 anchors**, one per dispatcher→family call line (48 into F3, 5 into F2, 5 into F4), recorded as *upstream
file · layer pair · callee · the enclosing function (unique in the file) · the call line*.  Anchoring on the
enclosing function rather than a line number is deliberate: a re-base should see "the call moved within its
function" as in place and "the function is gone or ambiguous" as drift, and that is exactly what `--check`
reports.  A re-base therefore starts by running `--check`: whatever it names is the anchor set to re-place.

The seeds below were the pre-T3 sketch (kept as the record of what the list was expected to contain); the TSV
is authoritative:

| upstream function (file) | seam | why |
|---|---|---|
| `ggml_cuda_calc_nwarps` (`mmvq.cu`) | `mmvq_rdna_nwarps()` at the top, returns 0 | **the model seam** — already conforms |
| `ggml_cuda_try_fuse` (`fusion.cu`) | `ggml_cuda_fusion_ext_try()` after the entry line | §3 |
| `ggml_cuda_fusion_add_alloc_deps` (`fusion.cu`) | `ggml_cuda_fusion_ext_add_alloc_deps()` at the per-node loop head | R08's three rules |
| `ggml_backend_sched_copy_input` (`ggml-backend.cpp`) | `ggml_cuda_sched_ext_copy_input()` declining, **before** the generic copy | the host-expert staging/take-over/gather |
| `ggml_backend_graph_optimize` (`ggml-backend.cpp`) | `params.add_scratch` + `params.has_eval_callback/full_graph/marks_only/allocs_only` (F0 fields) | the delivery's graph-pass contract |
| `ggml_backend_sched_set_copy_callback` call site (`llama-context.cpp`) | one registration line; the callback body is a delivery TU | measured: the callback is a **gate** — returning true short-circuits the scheduler, so `sched_copy_experts` must answer only for the dormant upstream `moe_cache` and decline for the delivery's own paths |
| `ggml_cuda_mul_mat_q` / `mul_mat_vec_q` / `mul_mat_vec_f` (`mmq.cu`, `mmvq.cu`, `mmvf.cu`) | additive params at the **end** (`swiglu`, `swiglu_dense`, `verify_band`, the quantizer's `type_src1`/`n_chunks`) | F2's API; upstream's call sites untouched by defaults |
| `quantize_*_cuda` (`quantize.cu`) | widened signatures + `ggml_cuda_quantize_mmq_q8_1_n_chunks()` | F2 |
| `common/arg.cpp` | one `add_opt()` line per delivery option, handler in a delivery TU | F7 owns the regeneration |
| `llama_model_loader::load_tensors` / `select_weight_buft` | additive `scale_meta` param + one hook call | R09's signature trap |

**Two seams the anchor list cannot express, and where they live instead:**

* **the hook table** (`ggml_cuda_moe_cache_ops`, T3): not a call line in an upstream file but a *pointer table*
  installed by the expert-cache engine.  It removes the only two real inversions the layer map found
  (`LAYER-MAP.md` §5.1) and its contract is §1's: install at init, NULL = not ours, the caller keeps its
  pre-install behaviour.  Declared in `ggml-cuda-moe-cache-hooks.cuh`; wired in T4's expert-cache step.
* **the fusion extension point**: one definition of `ggml_cuda_try_fuse` (this tree: `ggml-cuda-try-fuse.cu`;
  on the r383 base: upstream's `fusion.cu`), called from exactly one place (`ggml-cuda.cu:9689`).  Both facts
  are asserted by `grep -c`, and that is the whole of the seam.

## 5. Guarding policy for every seam

Per `AGENTS.md` ("Default-on policy"):

* a seam that improves performance or correctness ships **on**, with a **kill switch** (`FOO=0`) registered
  in `DIAGNOSTIC.md`;
* a seam that is a *tuning value* or an *option* is registered in `ENVIRONMENT.md`;
* a kill switch for a correctness risk (a bisect knob, a known-bad workaround) may be default-off — and says
  so;
* **no seam is added without its variable being catalogued**, and the two catalogues share section numbers.

## 6. Seam checklist (paste into a new block's commit message)

```
[ ] the block's logic is in a delivery-owned TU/header; the upstream file has only seam lines
[ ] every seam entry point can decline (0/false = not ours) and upstream's path still runs
[ ] signature changes are additive, at the END, with defaults
[ ] any new struct field is appended; positional initialisers checked
[ ] every seam line is in SEAMS.md §4 with its anchor and a grep that returns 1
[ ] every env var / option is catalogued (ENVIRONMENT.md or DIAGNOSTIC.md)
[ ] the block references no symbol from a later layer (check-block-closure.py: 0 violations)
[ ] a verbatim move: no code was rewritten while it moved (rule 13)
```
