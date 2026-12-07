# graph-replay-src-type — compare each source's TYPE in the CUDA graph replay identity

**Status:** cut against **`8e821c729`** (`git apply --check` clean there); **the mechanism is measured, the patch
itself is not yet built or run on unadulterated upstream** — see *Validation*.  **NOT in the delivery as a
patch:** the delivery's own half of this is folded into blocks `0012`/`0016` (its replay guard is the
`src_properties`/`prop_srcs` re-expression of the same `node_properties`), so applying this on top of the
delivery would double-apply the hunk.

`TODO` #454 tracks filing it.

## What it is

`ggml_cuda_graph::node_properties` is the replay guard: `ggml_cuda_graph_update_required()` refills it from the
live graph on every `graph_compute` and compares it to what the captured graph recorded.  The node header is
copied verbatim, and for every non-null source it records the **data pointer**, **`ne`** and **`nb`** — but not
the source's **type**.

The type is what selects the kernel: a quantised type's dequantisation and block size, `ggml_is_quantized()`,
`ggml_needs_scale()`, `ggml_cuda_should_use_mmq()`'s type rows.  Two types can agree on pointer and geometry:

| pair | why they agree | what the wrong kernel does |
|---|---|---|
| `iq3_s` / `q3_K` | both **110 bytes** per 256-element block | reads a 4-bit block layout as a 6-bit one: NaN |
| `f16` / `bf16` | both **2 bytes** per element | widens bf16 bits as f16: error ~0.5 |

so a graph captured for one replays for the other and the GPU runs arithmetic that was never going to be right.
The fix records the type; the existing `memcmp` over the whole `node_properties` then covers it.

## Validation

**On the delivery tree (measured, and where the defect was found).**  `test-backend-ops -o MUL_MAT_ID` with
graphs ON read **1504/1506**: `q3_K,n_mats=37,n_used=2,m=65,n=3` → NaN and `bf16,n_mats=8,n_used=1,m=512,n=4`
→ ERR ~0.5, both after an earlier case of the other type had captured the graph.  `GGML_CUDA_DISABLE_VERIFY_GRAPHS=1`
and `GGML_CUDA_DISABLE_GRAPHS=1` both read 1506/1506, and the same matrix minus the `skip=1` cases read
1104/1104 — so the trigger is the skip cases having run (they became `supported` for CUDA in `d27064223`, #33618),
not any case's arithmetic.  With the type compared: **1506/1506 on every backend**, `-p type_a=f8_e4m3` unchanged,
and the delivery's own decode is untouched (identical `GGML_CUDA_GRAPH_TRACE` census: `direct=777 replay=26715
capture=390 properties_changed=6` before and after, byte-identical text) — a real model never changes a weight's
type at a fixed address, so the compare can only prevent a wrong replay.

**What was NOT validated (the reason this is a candidate, not a PR).**  The patch above has not been **built or
run** against unadulterated upstream: the delivery's guard is the same mechanism re-expressed (a packed
`prop_srcs` run instead of the fixed `GGML_MAX_SRC` arrays), so the *mechanism* carries over exactly, but the
hunk is upstream's own text and owes its own build.  Re-running `-o MUL_MAT_ID` with graphs ON on a pure upstream
build at `8e821c729` is the whole check (it should read 1504/1506 before this patch and 1506/1506 after — the
`skip=1` cases exist upstream since #33618, so no harness change is needed).

## Why upstream cares

The collision needs two graphs that agree on the cache key and on every recorded property, which a model does not
produce.  It is nonetheless a *silent wrong-answer* path rather than a crash: any harness, test case or future
scheduler path that rebuilds graphs at recycled addresses can hit it, and the failure looks like a kernel bug
(the delivery spent a session attributing it to the delivery's own kernels before the trace named the guard).
It is a two-line change with no fast-path cost — the struct is compared with one `memcmp` either way.
