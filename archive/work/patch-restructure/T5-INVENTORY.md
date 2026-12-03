# T5-INVENTORY — the F5/F6 footprint, measured (2026-11-29, dev tree `d04cd31ba`)

T5 moves the runtime features and the model/loader/context seams (F5/F6).  This file is its *measurement*, the
same way `LAYER-MAP.md` was T2's: what the delivery actually adds to each upstream F5/F6 file, by block, so the
order of work is chosen from numbers and not from the layer map's prose.

Reproduce:

```bash
python3 - <<'EOF'
import glob, re, collections
FILES = ["src/llama-context.cpp","src/llama-kv-cache.cpp","src/llama-model-loader.cpp",
         "src/llama-model.cpp","src/llama-graph.cpp","src/llama-ext.h","src/llama-cparams.h"]
for p in sorted(glob.glob("patches/0*.patch")):
    blk, txt = p.split("/")[-1][:4], open(p, errors="replace").read()
    for m in re.finditer(r'^diff --git a/(\S+) b/(\S+)\s*$(.*?)(?=^diff --git |\Z)', txt, re.M|re.S):
        if m.group(2) in FILES:
            print(blk, m.group(2), sum(1 for l in m.group(3).split("\n") if l.startswith("+") and not l.startswith("+++")))
EOF
```

## 1. What T5 is NOT: it pays no layer debt

The layer-closure read on the restructured tree (`measure.py --relocate`, 66 rows) contains **no F5/F6 upward
reference except the 7 late-bound proc-address lookups** (`LAYER-MAP.md` §5.3, explicitly deferred: no compile- or
link-time dependency, and the caller handles `nullptr`).  So T5 is **not** a layer-closure task.  What it buys is
**re-base surface**: how much of upstream's hot generic files a re-base has to re-resolve by hand.

That distinction decides whether T5 should move code at all, and it is the maintainer's call (the campaign's
standing directive: delivery code is presumed load-bearing, and rule 13's burden of proof sits on any change).

## 2. The footprint: 9 356 added lines in 7 upstream files

| file | total | blocks (block: added lines) |
|---|---:|---|
| `src/llama-context.cpp` | **3249** | 0012:1590 0005:620 0010:446 0009:381 0000:92 0002:61 0014:29 0013:18 0003:5 0011:4 0300:3 |
| `src/llama-model-loader.cpp` | **2659** | 0014:865 0015:803 0009:684 0000:164 0012:94 0011:49 |
| `src/llama-kv-cache.cpp` | **2035** | 0014:1346 0012:359 0005:275 0011:50 0009:5 |
| `src/llama-model.cpp` | 918 | 0009:304 0014:212 0013:149 0012:107 0010:65 0011:44 0000:17 0002:8 0300:7 0003:5 |
| `src/llama-graph.cpp` | 297 | 0005:152 0003:80 0012:28 0011:22 0010:8 0013:7 |
| `src/llama-ext.h` | 171 | 0014:90 0010:40 0012:20 0009:11 0002:10 |
| `src/llama-cparams.h` | 27 | 0009:11 0014:9 0005:4 0013:2 0002:1 |

By feature (summing the block's cells):

| block | feature | F5/F6 lines | its own gate |
|---|---|---:|---|
| 0014 | streamed KV (`--kv-window`, attendance pool, MTP draft ring) | ~2551 | `gate-kv-residency.sh`, `gate-spec-draft-window.sh` |
| 0012 | campaign remainder (CPU wins, state copy, Meta split state) | ~2198 | `gate-seqpar.sh`, `gate-state-pipe.sh` |
| 0015 | UMA GTT expert store | 803 | `gate-uma-experts.sh` |
| 0009 | host-resident MoE (iface, cache, pool) | ~1385 | `gate-host-pool.sh`, `gate-moe-promise.sh` |
| 0005 | FA band, native K/V, GQA-6 fold | ~1051 | `gate-gqa6-fold.sh`, `gate-prefill-logits.sh` |
| 0010 | slab, fusion dispatcher, graph capture | ~527 | `gate-graph-replay-width.sh`, `gate-node-budget.sh` |
| 0013 | MTP draft vocabulary subset | ~176 | `gate-mtp-dev-rows.sh` (partial) |
| 0000/0002/0003/0011/0300 | foundation, adaptive MTP, chunked GDN, qwen4exp, `-sm relaxed-tensor` | ~460 | as their own steps |

## 3. `common/arg.cpp` is already in the sanctioned seam form — do not move it

399 added lines, 11 blocks.  Shape histogram of the added lines: **124 are help/example strings** (`"…",` and
`.set_examples`), **11 are `add_opt(common_arg(...))` registrations**, **8 are the `[](common_params &, const
std::string &)` handler lambdas** (validation + the param assignment: 7 `throw std::invalid_argument`), the rest is
punctuation.  So the file already satisfies T5's stated form — *one registration line + a small handler* — and its
11-block contention is **inherent**: upstream's `arg.cpp` is the only place an option can be registered.  There is
nothing to move here, and no seam header would help.

## 3b. Hunk structure: new functions, or spliced into upstream's flow?

The number that decides "self-contained" is how much of a block's body is *new code* rather than edits inside
upstream functions:

| block · file | hunks | added lines | largest hunk | hunks ≥25 added lines |
|---|---:|---:|---:|---:|
| 0014 · `llama-kv-cache.cpp` | 18 | 1346 | 429 | **11** |
| 0014 · `llama-model-loader.cpp` | 7 | 865 | 811 | 2 |
| 0015 · `llama-model-loader.cpp` | 8 | 803 | 679 | 3 |

Read: the bodies are mostly **new functions / new members** (11 of 0014's 18 kv-cache hunks are ≥25 lines, and the
loader blocks are one 811- and one 679-line addition), with a handful of small splices — and those small splices are
the seam.  That is the *best* case for a move (self-contained bodies + few call sites), which supports taking 0014
first among the big bodies.

## 4. What the measurement implies (for the sequencing decision)

1. **The large bodies are the work, and they are the least-gated code in the delivery.** `llama-context.cpp`
   (3249), `model-loader.cpp` (2659) and `kv-cache.cpp` (2035) hold real feature logic (a 1590-line block 12
   body; 865 + 803 lines of the expert-store/streamed-KV loaders; 1346 lines of the KV region mirror).  Moving
   them is a *re-expression* of delivery code under rule 13, so each move owes its feature's gate plus a measured
   A/B — and a wrong move here is invisible to text (it is loader/context plumbing).
2. **The features with the strongest existing gates are the cheapest to move safely.** 0014 (streamed KV) and
   0015 (GTT store) both have dedicated gates that exercise their code directly; 0012's state-copy and Meta
   split-state halves have `gate-state-pipe.sh` / `gate-seqpar.sh`.
3. **A "one seam header + one handler call per hook" split is only meaningful where the delivery logic is
   self-contained.** Several of these bodies are *not* (they interleave with upstream's own context/loader flow at
   many points — e.g. the block-12 body in `llama-context.cpp`), and splitting those into a delivery TU means
   passing upstream state through an opaque handle: a large diff with no gate that can see it.

**Recommendation (needs the maintainer's decision):** do not relocate F5/F6 for its own sake.  Take the
`common/arg.cpp` result as the model — *the seam form is satisfied where the handler is small, and contention
there is inherent* — and spend T5's effort on the two features whose bodies are self-contained **and** gated
(0014 streamed KV, then 0015 GTT store), leaving the interleaved bodies in place with a recorded reason.  The
alternative ordering (T6 first, so T7's block-level checker is green and the re-cut is not waiting on T5) is at
least as defensible, and cheaper.

## 5. Progress log (path (a), decided 2026-11-29)

| slice | what moved | gate |
|---|---|---|---|
| **5** | **0014 streamed KV**: the sequence-**parking** machinery, **304 lines, no interface** (every dep inside the block): `LLAMA_KV_PARK_DEBUG`, `park_bound`, `park_refresh`, `park_move` (79), `park_compact`, `seq_park` (81), `seq_unpark` (48), `seq_parked`, `can_park`. `llama-kv-cache.cpp` 3834 → **3530** | `gate-park-idle-slots.sh` **PASS** (non-vacuous: 6 park + 2 unpark moves traced, all four arms byte-identical to lazy-off) + text arms |
| **4** | **0014 streamed KV** | **360 lines, no interface**: the pool's views/accessors (`kv_pool_view` + `get_k_pool`/`get_v_pool`, `has_kv_pool`, `build_kv_pool_resolve`, `build_kv_pool_drop`, six 3-line context forwards) and **block 05's derived kq mask** (`kq_mask_derivable*`, `set_input_kq_derived`, 231 lines). `llama-kv-cache.cpp` 4194 → **3834** | `gate-prefill-logits.sh` **0.000000 / 100.000 %** (derived mask is prefill code) + `gate-kv-residency.sh` **PASS, 67** + text arms |
| **3** | **0014 streamed KV** | nine whole member definitions, **146 lines, ZERO interface** (measured: no file-local dependency at all): `kv_pool_bytes`, `is_streaming`, `~llama_kv_cache`, `kv_pool_page_cells`, `kv_pool_blocks_per_row`, `kv_pool_serves`, `kv_pool_invalidate`, `llama_kv_cache_context::kv_pool_serves`, `grow_regions`. `llama-kv-cache.cpp` 4340 → **4194** | `gate-kv-residency.sh` **PASS, 67 checks**; text arms + KLD unchanged |
| **2** | **0014 streamed KV** | the constructor's window / attendance-pool setup: a single contiguous **328-line** insertion out of `llama_kv_cache::llama_kv_cache` into `llama_kv_cache::kv_window_setup(...)` in `src/llama-kv-region.cpp`. `llama-kv-cache.cpp` 4666 → 4340 (**754 out of this file** since T5 began). Interface: **10** constructor inputs the block really reads (`kv_size`, `type_k`, `type_v`, `no_alloc`, `offload`, `n_layer`, the layer filter, `v_enabled`, `kv_pool_capable`, `kv_pool_cells`); `is_mla` recomputed; `model`/`hparams`/`v_trans`/`other` are members. Verbatim otherwise | `gate-kv-residency.sh` **PASS, 67 checks**; text arms + KLD unchanged |
| **1** | **0014 streamed KV** | the whole KV region/pool **provider block**, 429 lines, out of `src/llama-kv-cache.cpp` (5094 → 4665) into `src/llama-kv-region.cpp` + `.h`; `static` dropped on the 12 helpers the cache calls, the 2 grow typedefs + the split-buft typedef + `llama_kv_spill_cost` + `g_kv_region_probe` moved to the header, `src/CMakeLists.txt` +1 line. `kv_pool_view` stays (used by the cache's own accessors). Interfaces: CLI/context half already in `llama-ext.h` | `gate-kv-residency.sh` **PASS** (the only gate that reaches it: the region is opt-in), text arms + KLD unchanged |

| **6** | **0014 streamed KV**: the constructor's **mirror-tensor + page-table splices** (`kv_region_buft_pick`, `kv_pool_mirror_setup`, `kv_pool_layer_tables`, `kv_pool_init_tables`), **`find_slot`'s window spill** (`find_slot_ring`, 141 lines incl. the issue-#297 ring fallback), **`memory_breakdown`'s placement walk** (`kv_memory_breakdown`) and the **`clear`/`seq_rm`/`seq_cp`/`seq_keep`/`prepare` splices** (`seq_rm_scan` + `park_refresh_if_any`/`park_give_up_copy`/`park_give_up_batch`) — 310 lines, **335 moved lines verified statement-for-statement**. Interface: **21 params over 10 members**, one unavoidable (the constructor's local context factory → `std::function`) and four taking `const char * func` so the moved bodies' log lines keep naming the *caller* (no log line may change). `llama-kv-cache.cpp` 3530 → **3220** | `gate-kv-residency.sh --window-only` PASS + `--pool-only` PASS (56 checks) + `gate-park-idle-slots.sh` PASS (non-vacuous) + text arms. Gate fixed in the delivery repo: a pool-**less** arm has no stats file by construction, and a group TERM reaches the subprocess worker twice (a measured race) |

| **7** | **0014 streamed KV, closed**: `get_n_kv_used` (the unpadded extent the window's spill boundary follows, issue #314 F7) + the context's two derived-mask forwards (block 05's, left behind by slice 4) — 9 moved lines, **zero interface** (both were whole functions). `llama-kv-cache.cpp` 3220 → **3197** | `gate-kv-residency.sh --window-only` PASS (19) + `gate-prefill-logits.sh` **0.000000 / 100.000 %** + text arms |

| **8** | **0015 + 0009, the loader**: the whole expert tier's loader side out of `src/llama-model-loader.cpp` into the new TU `src/llama-expert-tier.cpp` — `host_expert_buft`, `set_host_experts_umem`, `host_expert_selected`, `plan_host_expert_placement` (193), `plan_gtt_expert_store` (653), `report_host_expert_placement` (58) and their three helpers — **1 170 lines, interface = 2 de-static'd helpers** (both declared in `llama-model-loader.h`; the compiler named them). `llama-model-loader.cpp` 3783 → **2613** (31 %) | `gate-host-pool.sh` **PASS, 59/59, all 13 arms** + its own KLD record/compare + text arms. `gate-uma-experts.sh` is not runnable on gfx1201 (discrete: the store is inert by design, the arms read empty censuses) |

| **9** | **0012, state pipeline**: `llama_context`'s staged state transport (`state_stage`, the per-device counters/events, `state_pipe_event`, `state_backend`) out of `llama-context.cpp` into the new TU `src/llama-state-pipe.cpp` — **269 lines, zero interface** (measured first: one of only 6 whole-definition hunks in a file with 168 inside-method ones). `llama-context.cpp` 7986 → **7717** | `gate-state-pipe.sh` **PASS** (pipe/copy0/pipe1/read1/sync, 5/5 cycles byte-identical, batched 0.36-0.64x sync vs a 3.0x bound) + text arms |
| **9b** | **measured and REVERTED**: `llama_model::max_host_weight_tensor_bytes` is a whole function but reaches `llama_model::impl`, defined in `llama-model.cpp` — a move needs that impl exposed.  "Whole function" is necessary, not sufficient. | — |

| **10** | **0009/0005, context seams**: five whole `llama_context` members out of `llama-context.cpp` into the new TU `src/llama-context-seams.cpp` — `sched_alt_select`/`sched_alt_for` (block 09's second scheduler), `kq_mask_kvs`/`kq_mask_packed_reachable` (block 05's derived mask) and `verify_batch_width` — **114 lines, zero interface**. `llama-context.cpp` 7717 → **7603** | `gate-prefill-logits.sh` **0.000000 / 100.000 %** + text arms.  `gate-spec-width-band.sh` (a getter's own gate) not run — recorded as owed, not claimed |
| **11** | **0014, loader**: `lazy_read::mlock_ranges` (125) out of `llama-model-loader.cpp` into `src/llama-expert-tier.cpp` — zero interface.  `llama-model-loader.cpp` 2613 → **2488** | `gate-host-read-transport.sh` **PASS** incl. its `mlock-hole`/`mlock-nohole` arms (this function's oracle) + text arms |
| **—** | **measured, NOT movable**: the ~800-line batched state-I/O region (`llama_io_write_host` / `llama_io_read_host`, hunks of 282 + 289 + 230) extends classes that are UPSTREAM's and declared in the same TU — the bodies move only if upstream's class declaration moves, which is a re-expression of upstream code.  Same class of finding as `max_host_weight_tensor_bytes` (impl-private). | — |

| **—** | **two attempts, both REVERTED (261129.032)**: (i) moving a rewritten method's whole definition into a delivery TU (loader, 1 113 lines, build green, `gate-host-pool` 59/59) — rejected because it parks ~1 900 lines of upstream code in our TU and turns every future upstream edit of those methods into a duplicate-definition merge; (ii) extracting `create_tensor`'s 18 delivery runs — 8 are blocks, **10 are fragments of upstream control flow** (`if`/`for` headers, `continue`, declarations whose scope spans upstream lines) and cannot be extracted without re-expressing upstream's flow.  **The achievable criterion is "every self-contained block"; the fragments are the seam.** | — |

**0014 is COMPLETE: `src/llama-kv-cache.cpp` 5094 → 3197 — 1897 delivery lines out of upstream's file (37 %), across 7
slices**, `src/llama-kv-region.cpp` 2062.  What is left in the cache TU is the **seam and nothing else**: one call
line per hook (10 members), the three one-statement `kv_pool_invalidate()`/`parked.clear()` splices, the
`has_v`/`ctx_kv`/view-context statements that are inherently interleaved with upstream's tensor creation, the
constructor's signature — plus ~45 lines of blocks **0011/0012** (`get_n_kv`'s `LLAMA_KV_N_PAD_*` body,
`kv_n_pad_prefill_default`, `graph_extra_entries`) which move with those features, not with 0014.

Interface cost, measured across the five slices (the predictor for the rest): **every block that was already a whole
function moved for free** (slices 1, 3, 4, 5); the only interface so far came from the one block that was
statements inside a function (slice 2: 10 constructor inputs, found by the compiler, no reasoning needed).

Remaining 0014 (~560 lines): the constructor's mirror-tensor + page-table splices (~34 + 23 + 34 + 23 plus three
small ones), the `find_slot` spill (~69 net), `memory_breakdown` (40 + 30), the `clear`/`seq_rm`/`seq_cp`/`seq_keep`
splices (~50), and a few 1-5 line tail hunks.  All are *inside* upstream methods, so each is the slice-2 shape (a member-function
extraction whose cost is the interface the compiler names).  Then 0015 (GTT store: one 679-line loader addition + 3 splices),
0012 (~2198, state copy + Meta split state), 0009 (~1385), 0005 (~1051).

## 6. T7 step 1 — the seam TUs split along BLOCK lines (2026-11-29, dev tree `f4fb459d4 (tag `t7-restructured`)`)

T5's four seam TUs followed the *feature*; the patches follow the *block*, and a file is created by exactly one
block's commit.  `patches/` is the attribution oracle (the earliest block that adds a definition); every function
T5 invented inherits the block whose statements it was extracted from.  **Moved VERBATIM** — no logic changed.

| step | what moved | interface | gate |
|---|---|---|---|
| **T7.1** | `src/llama-kv-mask.cpp` (NEW, 295) out of `llama-kv-region.cpp`: block 05's derived kq mask — `kq_mask_derived_multiseq_enabled`, `kq_mask_derivable_seqs`, `kq_mask_derivable`, `set_input_kq_derived`, `KQ_DERIVED_SEQ_STRIDE` and the two `llama_kv_cache_context` forwards | none (whole functions) | `gate-prefill-logits.sh` **0.000000 / 100.000 %** |
| **T7.2** | `src/llama-kv-park.cpp` (NEW, 394) out of `llama-kv-region.cpp`: block 12's parking — `llama_kv_park_debug`, `park_bound`, `park_refresh`, `park_move`, `park_compact`, `llama_kv_cache_seq_run`, `seq_park`, `seq_unpark`, `seq_parked`, `can_park`, `seq_rm_scan`, `park_refresh_if_any`, `park_give_up_copy`, `park_give_up_batch` | none | `gate-park-idle-slots.sh` **PASS** (non-vacuous: parkoff differs on every request) + `gate-kv-residency --window-only/--pool-only` **PASS** |
| **T7.3** | `src/llama-kv-region.cpp` 2062 → **1408**: block 14 keeps the provider, `kv_window_setup`, the pool members/views, the constructor splices, `find_slot_ring`, `kv_memory_breakdown`, `get_n_kv_used` | none | as T7.2 |
| **T7.4** | `src/llama-expert-gtt.cpp` (NEW, 701) out of `llama-expert-tier.cpp`: block 15's `plan_gtt_expert_store` | **1 declaration**: `host_expert_layer_of` de-static'd and declared in `llama-model-loader.h` (the compiler named it; same shape as slice 8's two helpers) | `gate-host-pool.sh` **59/59** (the store is inert on a discrete GPU by design) |
| **T7.5** | `src/llama-loader-mlock.cpp` (NEW, 149) out of `llama-expert-tier.cpp`: block 00's `lazy_read::mlock_ranges` | none | `gate-host-read-transport.sh` **30/30**, incl. `mlock-hole` (47962 MiB of holes left pageable, 322 MiB pinned) and `mlock-nohole` |
| **T7.6** | `src/llama-expert-tier.cpp` 1333 → **534**: block 09 keeps `llama_host_experts_mode_apply`, `host_expert_buft`, `host_experts_available_bytes`, `host_expert_layer_of`, `host_expert_selected`, `plan_host_expert_placement`, `report_host_expert_placement` | — | as T7.4 |
| **T7.7** | `src/llama-context-mask.cpp` (NEW, 70) out of `llama-context-seams.cpp`: block 05's `kq_mask_kvs`, `kq_mask_packed_reachable` | none | `gate-prefill-logits.sh` **0.000000 / 100.000 %** |
| **T7.8** | `src/llama-context-seams.cpp` 157 → **105**: block 09 keeps `sched_alt_select`/`sched_alt_for`; **0012's `verify_batch_width` stays** (a later block's code in an earlier block's file is legal) | none | text arms |
| — | `src/llama-state-pipe.cpp` (307) | already one block (0012) | measured, not moved |

**Two attribution corrections** (both measured, both against `COLD-START.md` §3's table as written):
`set_host_experts_umem` is introduced by **0014**, not 0015 (`patches/0014`, the `+` definition), and
`verify_batch_width` by **0012**, not 0005 (`patches/0012`, both the declaration and the body).  Each is **later**
than the creator of the file it sits in, so neither creates an inversion and neither needs its own TU: it is added
into that file by its own block's commit.

**The direction that matters, measured**: for each resulting file, scan every line for tokens that some *later*
block introduces.  Result: **no new inversion**.  The hits are all legal, and they split into the two classes the
re-cut must handle:
* the one **allowlisted edge**: `park_move` (0012) -> `kv_pool_invalidate` (0014) — `patches/BLOCK-CLOSURE-ALLOW.tsv`;
* **later-block amendments inside an earlier block's function** (4, all legal): 0014's `kv_region || kv_pool_page`
   decline inside 0012's `seq_park`; 0015's `plan_gtt_expert_store(...)` call inside 0009's
   `plan_host_expert_placement`; 0009's `avail = host_experts_available_bytes()` and 0015's
   `LLAMA_LAZY_MLOCK_RESERVE_MIB` reserve block inside 0000's `mlock_ranges`.

**What that last list means for the chain**: a *function body* carries several blocks' lines, so a block's commit is
a set of `+` lines, not a set of files.  Splitting the TUs makes the **file** boundary honest (the earlier block can
own the file it must create); it does not remove line-level attribution, which is the chain's real work.

**Accepted**: build green (no new warnings); text arms **1c5d32ac537d / 1c5d32ac537d / 923e256a18a4**; layer closure
**66** (unchanged — the new files are `src/` (`F5`, seam `F6`) like their sources, the layer assignment of their
*content* is a re-cut mapping question, not this step's).  Note the instrument's own boundary: `layer_closure.py`
scans the 574 files in `inventory.tsv`, which is derived from `patches/`, so the five newly created TUs are outside it
until the re-cut adds them — the same blind spot T5's four TUs had, and it clears at the chain step.
