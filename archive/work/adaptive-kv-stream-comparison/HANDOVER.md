# HANDOVER → the implementation session (overlapped KV streaming)

> **Session 2 has landed (S0 + S1 + S2).**  This file is the ORIGINAL brief for that session; the current state,
> every measured arm, the two corrections and the travel kit are in [`PROGRESS.md`](PROGRESS.md), and **S3**
> (prefill) has its own brief in [`HANDOVER-S3.md`](HANDOVER-S3.md) + [`PROMPT-S3.md`](PROMPT-S3.md).  Read those
> before this one.


Read this, then `DESIGN-overlapped-kv.md` (the architecture and the measurements behind it), then `README.md` (the
original study — §4/S2 is what this campaign is implementing).  Do **not** re-derive the design decisions: §0 of
the design document names them and §1 is the measurement that picks each one.

## The state you inherit

| | |
|---|---|
| delivery repo | `~/llama-cpp-rdna-boosts`, branch **`wip/adaptive-kv-stage`** (cut from `main` @ r412).  `main` is clean and must stay clean until the amendment is approved. |
| fork tree | `~/llama.cpp`, branch **`wip/adaptive-kv-stage`** (cut from the r412 `rdna-boosts` tip `7a1ca31e1`, tree `6621312e37`).  `rdna-boosts` is pristine — do not commit on it, do not push it. |
| build | `~/bin/build-llama-rocm` → `build-rocm` (`all` profile, ROCm 10.2).  Nothing has been changed yet, so it is up to date. |
| campaign dir | `archive/work/adaptive-kv-stream-comparison/` — `README.md` (study), `DESIGN-overlapped-kv.md` (**the plan**), `probes/` (four working probes), this file. |
| git | **commit on the campaign branches only.**  The fork tree's changes stay uncommitted-or-committed on `wip/adaptive-kv-stage`, never on `rdna-boosts`. |
| tracking | **no `TODO.md` handle, and do not take one.**  The campaign is tracked in `wip/CAMPAIGNS.md`, and `TODO.md` is left exactly as `main` has it so the two branches do not conflict; a delivery handle is taken only when the maintainer decides on the block `0014` amendment. |

## The goal, in one sentence

The windowed KV's spilled cells are read **in place over PCIe by the attention kernel, fully exposed** (measured
today: 28.2 → 15.3 t/s at 63 k, −45.7 %).  Prefetch them into a **2-slot device staging ring with the copy engine,
one KV layer ahead**, and let the attention read **two contiguous spans** (staged prefix + region) — the bytes are
identical, so the claim is exactness (KLD 0.000000), not "bit-identical text by luck".

## Build order (the design's §4; do not reorder)

| phase | deliverable | gate before advancing |
|---|---|---|
| **S0** | kernel params + `fattn_kv_row()` + registry plumbing, `n_stage` always **0** | §7.2 S0 — the default arm, the windowed arm **and** the tile-family arm are text-identical; `GGML_HIP_NO_VMM=ON` still links |
| **S1** | the `thp` pinned mirror (`mmap`+THP+`hipHostRegister`), filled at slide time, never read | §7.2 S1 — mirror vs region byte-compare `bad=0`; `check-windows-portability.sh` green |
| **S2** | slot ring + the §2.2 protocol + the two-span read.  **This is the win** | §7.2 S2 = C1 + C2 + C3 **and every arm of §7.3** (park/defrag, state, shift, pool exclusion, a slide, a refused fill, `-sm tensor` declined) |
| **S3** | prefill through the same ring (nothing new should be needed — prove it) | §7.2 S3 |
| **S4** | *optional, separate change*: move the authority out of the VA, drop the mirror and the flip apparatus | the full release ladder |

**Stop and report after S2's numbers.**  S2 is where the maintainer decides whether this becomes a block-14
amendment (which needs the explicit go-ahead — `AGENTS.md`: a block change is never a gate outcome).  S4 is a
bigger, *simplifying* change and needs its own decision once S2's win is on the table.

## The six things most likely to go wrong

1. **`n_stage` must come from `lead_bytes / nb1`, never from a cell count.**  The region's boundary is quantised
   *down* to a map unit and only grows, so `lead_bytes/nb1 <= lead_cells`.  Staging more rows than were actually
   spilled reads device-resident bytes that are not in the mirror.  (`DESIGN` §6.1 item 1.)
2. **A write into the lead must dirty the mirror.**  Park/defrag, context shift, state save/restore, prompt-cache
   load, `set_tensor`, `memset_tensor`, `set_tensor_2d`.  Freeze via `kv_stage_dirty` + a refresh on the next fill,
   and prove it with `LLAMA_KV_STAGE_VERIFY=1` on the arms in §7.3.
3. **A captured HIP graph bakes the kernel args** — this build has `GGML_CUDA_GRAPHS=ON` and the capture wraps the
   whole graph compute (`ggml-cuda.cu:10269`).  So the fill sequence either becomes part of the graph (fine and
   desirable — test it first) or the windowed KV declines capture; and **a slide must call
   `ggml_cuda_graph_mem_freed(device)`** (`ggml-cuda.cu:996`, the FA staging arena's precedent) or the stage serves
   the previous boundary's rows with no symptom at all.  `DESIGN` §2.3.
4. **The kernel edit must be `nullptr`-clean.**  `n_stage == 0` is every default run's path.  One hoisted pointer
   or one missing `V_is_K_view` case silently changes every model.  S0 exists solely to prove this before any
   slot exists.
5. **Do not remap VA** (design `D4`) and **do not source the fill from the region's host mapping** (design `D2`) —
   both are measured dead ends and both "look simpler" while you are writing them.
6. **Text at `-n 64` is a coin flip** (`TODO` #412).  Use the KLD arm first, `scripts/textbasin.sh` for any long
   text claim, and `-n 20` as the exact anchor.

## Where the code hooks are (verified this session)

| what | where |
|---|---|
| the KV row fetch, all five live sites | `ggml/src/ggml-cuda/fattn-mma-f16.cuh:606`, `:695`, `:797`, `:838`, and the band fetch-ahead `:1057` |
| their call sites | `:1255`, `:1299`, `:1639`, `:1666`, `:2120` |
| the kernel + its `K_h2`/`V_h2`/`kv_native` construction | `:2693`, `:2840`, `:2845`, `:2880` |
| the launcher (has `K`, `V`, `ctx.stream()`, `ctx.copy_stream()`) | `ggml/src/ggml-cuda/fattn-common.cuh:2283` (`K`/`V` at `:2307`) — `copy_stream()` is `common.cuh:2807` |
| the single graph seam every model passes | `src/llama-graph.cpp:3606` `llm_graph_context::build_attn`, after `k = mctx_cur->get_k(...)` (≈`3652`) |
| the KV views (why `data` is a stable per-layer key with one stream) | `src/llama-kv-cache.cpp:1439` (`get_k`), `:1459` (`get_v`) |
| the region: the slide, the per-tensor watermarks | `ggml/src/ggml-cuda/ggml-cuda.cu:3599` `ggml_backend_cuda_kv_region_grow_cells`; `vmm_tens` at `:2107`; buffer alloc `:3431`; iface table `:4247` |
| the window's placement decision and its WARN | `src/llama-kv-region.cpp:448` `kv_window_setup`; grow fan-out `:906` |
| the cache→backend proc-address pattern to copy | `src/llama-kv-region.cpp:405` `llama_kv_region_grow_hook` |
| the `thp` pinned allocation to lift (do not re-derive) | `ggml/src/ggml-cuda/moe-expert-cache.cu:3198` `pool_mmap_thp_alloc` / `pool_mmap_thp_pin` — it already carries the POSIX guard and the `cudaHostGetDevicePointer` fallback |
| the copy-stream + event-fence pattern | `ggml/src/ggml-cuda/ggml-cuda-moe-cache-hooks.cu:96` (`stage_upload`), `moe-expert-cache.cu:11364` (record/wait ordering) |
| the fit's existing spill charge | `common/fit.cpp` (add the ring to VRAM, the mirror to RAM) |

## Instruments you will need

```bash
# exactness (the strong arm) — 0.000000 or it is a wrong address
./scripts/gate-prefill-logits.sh --ab "LLAMA_KV_STAGE=0"
# text (spread-aware; never a raw hash at -n > 200)
./scripts/textbasin.sh --help
# the window/pool owners
./scripts/gate-kv-residency.sh
# RAM / state / fault classes
grep -E "MemFree|MemAvailable|Mlocked" /proc/meminfo ; ./scripts/check-gpu-faults.sh <log>
```

New env vars you will add go in **`DIAGNOSTIC.md` §17.0** (they are all kill-switches/diagnostics; the feature
itself is default-on when a window is active, with no user knob — `AGENTS.md`, default-on policy).  Named in the
design: `LLAMA_KV_STAGE` (kill switch), `LLAMA_KV_STAGE_SLOTS`, `LLAMA_KV_STAGE_DEBUG`, `LLAMA_KV_STAGE_VERIFY`,
`LLAMA_KV_STAGE_MIRROR_FAULT`.

## The second half of the goal — the knob cleanup (design §8)

Do not do it in the same change as S2.  When S2's win is accepted, the amendment carries: `--kv-resident-mib N`
(primary, MiB), an optional `--kv-resident-mib-decode`, the window-vs-pool **choice** derived from the budget, the
`--kv-region-pool` alias retired, and — with S4 — the deletion of `LLAMA_KV_REGION_QUARANTINE`, `_CANARY`,
`_TRACE`, `_DUMP`, `_SPILL_SKIP`, `_UNIT_MIB`, `_MAP_MAX_MIB` and the flip machinery.  That last column is where
the campaign's real simplification lives (`DESIGN` §8.3): the knob count is a symptom of the spill living inside
the KV's own VA, and S4 is the change that removes the cause.

## Rules that bite here

- `llama-cli` needs `--single-turn` (+ `--no-display-prompt`); everything blocking goes in `timeout`.
- **`-lv` per arm**: no `-lv` on a rate/text arm, **`-lv 4`** for the census.  Never `-lv 3`.
- Pin `HIP_VISIBLE_DEVICES` on every multi-device arm.
- One arm at a time, never parallel.  `ROCBLAS_USE_HIPBLASLT=0` for any fresh-process comparison.
- Do not apply anything from `wip/` to the fork's `rdna-boosts`; do not push anything anywhere.
- Report findings **before** committing a delivery-affecting change.  Nothing here is delivery-affecting until the
  maintainer approves the amendment.
