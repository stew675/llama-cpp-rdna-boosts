# SCOPE — the measured collision surface (snapshot of 2026-11-30)

Everything here is derived, never remembered.  Regenerate with [`scope.sh`](scope.sh):

```
./scope.sh            # base=release.json.base  tip=origin/master  deliv=rebase-261130/carry
```

```
scope: base=919794500 tip=origin/master deliv=rebase-261130/carry
  upstream commits   269
  delivery files     587
  upstream files     1285
  overlapping files  146
  colliding commits  148
```

`CONFLICT-MAP.tsv` is the ordered list (ordinal = position in `git rev-list --reverse base..tip`, so
ordinals are directly comparable to the ladder's progress).  `BLOCK-SURFACE.tsv` is the same surface
turned sideways: per delivery block, which shared files it carries and how hard upstream moved them.

---

## 1. The shape of the delta

| | |
|---|---|
| upstream commits | 269 (2026-11-19 → 2026-11-30) |
| …of which touch **no** delivery file | **121** — phase-A clean merges |
| …of which touch ≥1 delivery file | **148** (55 %) — of these most are one-line/two-line ports |
| shared files | **146** of the delivery's 587 and upstream's 1 285 |
| shared files that are generated FA instances | **25** — resolved by re-running `generate_cu_files.py`, never by hand |

**The 148 colliding commits are not 148 decisions.**  The distribution is long-tailed: the top 10 carry
half the semantic weight, the other 138 are rows in a table, enum values, `#include` moves, a new
`bool` parameter with a default, a new `GGML_TYPE` in a switch, or a doc line.  Phase A's job is to pay
the cheap 138 in a merge and hand the expensive 10 to a hop.

Colliding commits by ordinal band (`CONFLICT-MAP.tsv`):

| band | colliding | what is in it |
|---|---|---|
| 001-072 | 44 | model additions, other backends, quantize CLI, `.scale` tensors, SIGMOID backward, `memset` fallback |
| 073-135 | 36 | **FA compact bias (073)**, **GDN replay (079)**, FA loader refactor (159 is later), async input copies (135), new model archs |
| 136-158 | 8 | hy_v4_flash iSWA (158), **FA data-loading refactor (159)** |
| 159-204 | 27 | BF16 src1 (183), FA indexed bias (204), Muon/other |
| 205-247 | 26 | **fp8/nvfp4 quant scales (221)**, HIP ddp sum-reduction (242) |
| 248-269 | 10 | the 22 commits after `db1165480`; **FA bias API cleanup (262)** is the big one |

---

## 2. The structural hot spots (the hops this campaign expects)

Ordered by ordinal.  Classification is the README §3 vocabulary; the *decision* for each is
[`DECISIONS.md`](DECISIONS.md).  Every one of these is **S1 (mechanism replacement)** or **S4 (breadth)** —
they are not line conflicts.

| ord | commit | files | delta | why it is structural |
|---|---|---|---|---|
| 073 | `239242322` ggml: compact bias on the existing FLASH_ATTN_EXT (#32740) | 14 | +222/−12 | **S1/S6**: adds a compact-bias representation to FA — the delivery's FA dispatch (tile/mma/band, native quant K/V, derived kq mask) is its own family with its own `src[]` budget.  First real hop. |
| 079 | `d35dc4d9e` GDN: use replay instead of rollback (#31669) | 32 | +1265/−231 | **S1**: replaces the per-token state-snapshot model block 0005 bounds with a replay model, at the op signature and in `llama-context.cpp`.  Touches `delta-net-base.cpp`, `ggml.c/.h`, `llama-graph.cpp`, `models/*`. |
| 135 | `62d6c8cb3` ggml: allow input async copies (#30685) | 20 | +72/−27 | **S1**: the graph-input upload path the delivery's async-input ring owns (`GGML_CUDA_ASYNC_INPUT*`, the batched upload kernel). |
| 159 | `94a1e4b72` CUDA: refactor & deduplicate FA data loading (#32901) | 34 | +743/−874 | **S1/S4**: makes the tile/mma instances K/V-typed and moves the loader out of the kernels.  The delivery's native-BF16 and native-quant K/V arms *are* loaders, and its `kv_rows` two-instantiation loader is a measured 8× (`TRAPS.md` T-6/T-7). |
| 183 | `09c141064` ggml: support a BF16 src1 in MUL_MAT / MUL_MAT_ID (#32533) | 14 | +406/−158 | **S1**: BF16 is a first-class delivery requirement; upstream's new `src1` typing crosses the delivery's quantizers and fusion predicates. |
| 204 | `2a335259c` FA with indexed bias (#33063) | 9 | +224/−106 | **S1/S6**: a second bias representation on FA, interacting with the delivery's derived kq mask and its `src[]` allocation. |
| 221 | `a38695013` ggml: quant scales for fp8 and nvfp4 (#28898) | **42** | +1091/−636 | **S4**: the widest single commit — a new scale representation threaded through every backend and the quantize/type dispatch tables the delivery extends per-type. |
| 242 | `ec3dac264` HIP: ddp path for sum reduction (#32215) | 10 | +102/−39 | **S1**: upstream touches the all-reduce/sum-reduction family the delivery's hybrid HIP all-reduce (block 0002) replaces. |
| 262 | `aa631e031` ggml: clean up FA bias API (#33178) | **23** | +268/−221 | **S4/S6**: rewrites the bias API introduced by 073/204 — the second bite at the same seam, *after* it was resolved.  Expect the resolution of 073/204 to be re-expressed here. |

Two more that are **S4 by file-set breadth** and must not be underestimated even though they are "model
support" commits (they add the seam a delivery feature sits on):

| ord | commit | files | why |
|---|---|---|---|
| 158 | `c94333133` model: hy_v4_flash on the DSA iSWA cache (#32960) | 12 | touches `llama-memory-hybrid-iswa.cpp`, `llama-kv-cache.cpp` — the delivery's streamed-KV / attendance-pool region (block 0014) |
| 161 | `5a09582d8` model: RAON-1-mini-preview (#32176) | 9 | `llama-graph.cpp` / `cparams` — the GDN/MTP seam |

**The honest expectation:** 6-9 hops.  It is *not* one re-cut, and it is *not* 148.

---

## 3. The per-block surface (what each block's re-cut will fight)

From `BLOCK-SURFACE.tsv`.  "shared" counts the block's files that upstream also touched (generated FA
instances included, and they are the easy ones).

| block | layer | files in block | shared with upstream | note |
|---|---|---|---|---|
| 0000 | F0 foundations / iface | 74 | 38 | `ggml.h`, `ggml.c`, scheduler, every backend's consistency edits — wide but shallow |
| 0001 | F1 context/pool/slab/arena/transport/capture | 90 | 27 | `ggml-cuda.cu` (upstream −2 379 lines!), `ggml-backend*.cpp`, the capture path |
| 0002 | F1 hybrid HIP all-reduce | 3 | **0** | upstream's 242 is the *sum reduction*; the all-reduce seam is still ours alone |
| 0003 | F2 quantize dispatch API | 51 | 21 | upstream 221 (fp8/nvfp4 scales) lands here |
| 0004 | F3 FA family | 312 | 13 (+ instances) | 279 are instances; the real surface is `fattn-tile/mma/band/common` |
| 0005 | F3 GDN family | 18 | 4 | small surface, but 079 is a mechanism replacement *behind* it |
| 0006 | F3 MoE family (MMB/topk/mwr) | 18 | 8 | |
| 0007 | F3 small kernels | 137 | 40 | 25 of those are FA instances; the rest is `norm*`, `rope`, `convert`, `set-rows`, `argsort` |
| 0008 | F3 expert-cache engine + slab residency | 18 | 10 | |
| 0009 | F3 TQ ternary | 4 | 1 | |
| 0010 | F3 qwen4exp hc/indexer | 16 | 6 | |
| 0011 | F4 fusion extension / ordering | 17 | 9 | |
| 0012 | F5 model/loader/graph/context seams | 162 | **68** | the widest by file count — `llama-model*`, `llama-graph*`, `models/*`, `llama-quant.cpp` (+2 921/−639!) |
| 0013 | F5/F6 adaptive MTP | 9 | 4 | |
| 0014 | F6 streamed KV | 25 | 8 | |
| 0015 | F6 UMA GTT expert store | 3 | 1 | |
| 0016 | F6 server admission/KV/duty/parking | 97 | 39 | `server-context.cpp`, `server-slot-sched.cpp` — 148's server commits |
| 0017 | F6/F7 CLI/args + generated docs | 7 | 4 | `common/arg.cpp`, the three generated docs |
| 0300 | F0/F1 `-sm relaxed-tensor` (TEMPORARY) | 11 | 9 | rides the `-sm` axis 0300 relaxes; drop/refresh with upstream's split changes |

### The ten hardest files (upstream churn inside the shared set)

| file | upstream + | upstream − | comment |
|---|---|---|---|
| `src/llama-quant.cpp` | 2 921 | 639 | the quantize CLI rewrite (072) — mostly *additive*, so a union |
| `tests/test-backend-ops.cpp` | 2 034 | 196 | new op cases; the delivery adds its own — additive, keep both |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | 199 | **2 379** | upstream **split it up** — the delivery's seams must be re-homed, not re-written |
| `ggml/src/ggml-cuda/fattn-common.cuh` | 330 | 29 | the FA loader refactor's home |
| `ggml/src/ggml.c` | 286 | 6 | type/op tables — the delivery extends them per-type |
| `src/models/models.h` | 267 | 10 | new archs; additive |
| `src/llama-model.cpp` | 255 | 181 | |
| `src/llama-graph.cpp` | 233 | 240 | the graph builder both sides own |
| `src/models/delta-net-base.cpp` | 222 | 55 | 079's home |
| `ggml/src/ggml-cuda/fattn-tile.cuh` / `fattn-mma-f16.cuh` | 195/157 | 227/249 | 159's home; the delivery's biggest measured win lives here (`TRAPS.md` T-7) |

---

## 4. The 22 tail commits (the snapshot moved after the old campaign's base)

The abandoned campaign laddered at **`db1165480`**; the snapshot tip is **`81a22ceb7`** = 22 commits
further.  This matters twice: (a) the old campaign's measurements are against a base that is now 22
commits stale, and (b) three of those 22 are real collisions:

| ord | commit | files | why it matters |
|---|---|---|---|
| 250 | `e18d1b215` models: MiniCPM5 MoE (#32644) | 4 | new MoE arch on `models.h` / `llama-graph` — additive |
| 255 | `bb5aacd61` ggml-cuda: GCN HIP sparse fattn (#30370) | 3 | a *new FA kernel variant* on the dispatch the delivery owns |
| 256 | `57577675a` server: `--json-schema` to chat parsing | 5 | `common/arg.cpp` + server — the 0017/0016 seam |
| 260 | `2f94007cc` vulkan: fold verify tokens + GQA heads into one FA row tile | 4 | another backend's FA restructure (inert on AMD, but the dispatch tables are shared) |
| 262 | `aa631e031` ggml: clean up FA bias API (#33178) | **23** | the widest tail commit — a second pass at the FA bias seam |
| 268 | `a346a49f8` model: add `get_yarn_attn_factor` | 4 | `llama-model*` / `models.h` — additive |

**The lesson for the ladder:** an upstream snapshot is a *moving* target.  Pin it.  `master` was fast-forwarded
to `81a22ceb7` on 2026-11-30 and is the campaign's target until the maintainer snapshots again; if it moves,
re-run `scope.sh` and append the new tail to this section rather than re-planning from scratch.

---

## 5. What this scope does NOT measure

* **The per-commit conflict count on the delivery tree.**  `CONFLICT-MAP.tsv` counts *shared files*; a
  5-file commit can be a clean auto-merge (an added function in a file both sides touch but on disjoint
  lines).  The real conflict count only exists once phase A has walked it — that is what the ledger records.
* **Correctness direction.**  Nothing here says whether upstream's version is better.  It cannot — that is
  an op-level measurement (`README.md` §0.1 rule 1).
* **The gate cost.**  A hop's validation tier is in [`PROCEDURE.md`](PROCEDURE.md) §5; the full ladder is
  hours, so it is spent once per hop and re-spent only if a hop changes a gated area.
