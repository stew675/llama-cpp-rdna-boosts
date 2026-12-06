# D104 — the port (option 1: union on upstream's typed-FA mechanism)

**Decision.** The maintainer, 2026-11-30: **option 1** — take upstream `94a1e4b72`'s typed-instance *mechanism*
and re-express the delivery's FA behaviour **inside** it.  The other four options are recorded (not taken) in
`DECISIONS.md` §"D104 — the STOP, characterised".

**What "the port" means mechanically, and why a whole-file starting point is not a replacement here.**  Upstream's
commit is a *rewrite* of the shared FA headers, so the resolution is not a per-region choice: for
`fattn-common.cuh`, `fattn-tile.cuh`, `fattn-mma-f16.cuh`, `fattn-vec.cuh` the port starts from upstream's
post-refactor text and **re-applies the delivery's mechanisms one at a time**, each enumerated below with where it
lands.  That re-expression — not the copy — is the deliverable, and it is judged by instruments that can see a
replacement: `preserve.py` (names), the **134-shape FA perf matrix** (T-30's class), the 7581-case FA correctness
matrix, `gate-prefill-logits.sh`, and same-seed text.

**Reference baselines, recorded on `2ab780e9b` (the pre-merge tip = the r383 FA structure) before the merge:**

| what | file |
|---|---|
| `test-backend-ops perf -o FLASH_ATTN_EXT -b ROCm0 -p 'hsk=(128\|256),hsv=(128\|256),nh=(8\|2)'` (134 shapes) | `~/.cache/rdna-boosts/gates/a159/fa134-baseline-2ab780e9b.txt` |
| `test-backend-ops -o FLASH_ATTN_EXT -b ROCm0` (correctness, 7581/7581 passed) | `~/.cache/rdna-boosts/gates/a159/fa-correctness-baseline-2ab780e9b.txt` |

## The delivery's FA surface that must survive — the checklist

Status per mechanism: `TODO` / `DONE <where>` / `DROPPED <decision>`.

### `fattn-common.cuh` (delivery delta +1471 lines)
| # | mechanism | status |
|---|---|---|
| C1 | `fattn_kq_group_masked` + `kq_derived_t` (the derived KQ mask, D101's `src[8..10]`) | TODO |
| C2 | `fattn_kv_native_t` + the native-K/V staging types (q8_0 / bf16 / q4_* chunk paths) | TODO |
| C3 | `ggml_cuda_fattn_convert_q8_0_chunk`, `..._dequantize_{q4_0,q4_1,q5_0,q5_1,q8_0,iq4_nl}_chunk`, `..._load_q8_0_chunk`, `ggml_cuda_fattn_q8_0_chunk_raw` (the F16-staging arena's chunk converters) | TODO |
| C4 | `vec_dot_fattn_vec_KQ_iq4_nl` + `dequantize_V_iq4_nl` (IQ4_NL native K/V) | TODO |
| C5 | env: `GGML_CUDA_FA_BAND_SKIP`, `GGML_CUDA_FA_COMBINE_Q8`, `GGML_CUDA_FA_MASK_SKIP`, `GGML_CUDA_FA_SPLIT_CONST`, `GGML_CUDA_FA_STAGE_CHUNK`, `GGML_CUDA_FA_STAGE_CHUNK_DEBUG` | TODO |
| C6 | the delivery's `launch_fattn` contract (force_split pin, the staging arena, per-launch `n_kv_max`) | TODO |

### `fattn-tile.cuh` / `fattn-tile.cu` (delivery delta +996 / +55)
| # | mechanism | status |
|---|---|---|
| T1 | `DECL_FATTN_TILE_CASE_TYPE` / `EXTERN_DECL_FATTN_TILE_CASE_TYPE` (the delivery's per-(DKQ,DV,**type**) instance form) → re-expressed as upstream's typed instances | TODO |
| T2 | `ggml_cuda_flash_attn_ext_tile_case_type` (host-side runtime K/V type switch) → replaced by typed instance dispatch | TODO |
| T3 | `flash_attn_tile_load_tile` / `_native` + `flash_attn_tile_rescale_VKQ` (the tile loader split) | TODO |
| T4 | `GGML_HIP_FA_TILE_GQA6_FOLD` + `fattn-tile-gqa6-fold.cuh` as its own instantiation (`ncols2 = 8`) + `ggml_cuda_flash_attn_ext_tile_gqa6_fold_case` | TODO |
| T5 | `GGML_CUDA_FATTN_TILE_Q_GLOBAL` (the `q_global` tile path, T-37's RDNA2 guard) | TODO |

### `fattn-mma-f16.cuh` (delivery delta +1394)
| # | mechanism | status |
|---|---|---|
| M1 | **T-30**: the two-instantiation loader — dense arm inline/select-free + `flash_attn_ext_f16_load_tile_rows` `__noinline__` | TODO |
| M2 | `flash_attn_ext_f16_load_tile_native` / `_bf16` (native BF16 + quantized K/V loads, T-32) | TODO |
| M3 | the RDNA band: `flash_attn_ext_f16_band_stage`, `..._band_fetch`, `flash_attn_ext_f16_band_batch`, the fetch-ahead ring, `parallel_blocks` split | TODO |
| M4 | `GGML_CUDA_FATTN_MMA_NATIVE_ARM`, `GGML_CUDA_FATTN_MMA_SCHED_FENCE` | TODO |
| M5 | the config tables (`ggml_cuda_fattn_mma_get_config_rdna*`), the band/wide cases `DECL_FATTN_MMA_F16_BAND_{WIDE_,}FETCH_AHEAD`, `DECL_FATTN_MMA_F16_BAND_WIDE_CASE` | TODO |
| M6 | `flash_attn_ext_f16_iter_barrier` (the multi-lane barrier) | TODO |

### `fattn.cu` (delivery delta +370)
| # | mechanism | status |
|---|---|---|
| D1 | `ggml_cuda_get_best_fattn_kernel` + the `kv_rows` (unified-KV) branch, `LLAMA_KV_ROWS_DISABLE` (opt-in since r359) | TODO |
| D2 | the band predicates / dispatch: `GGML_CUDA_FA_WMMA_256`, `GGML_CUDA_FA_WMMA_MAX_HEAD`, `GGML_CUDA_FA_RDNA3_WMMA_512`, `GGML_CUDA_FA_RDNA4_GQA_STOCK`, `GGML_HIP_FA_BAND_WIDE` | TODO |
| D3 | `GGML_CUDA_FA_KQ_BLOCKS_{REUSE,CENSUS}` + `fattn_kq_blocks_reuse_on`, `ggml_cuda_fattn_kq_blocks_free` | TODO |
| D4 | `ggml_cuda_fattn_new_graph_eval` + `ggml_cuda_fattn_kv_pair_native_host_install` (the per-graph staging ownership) | TODO |

### build plumbing
| # | mechanism | status |
|---|---|---|
| B1 | `generate_cu_files.py`: `TYPES_KV += IQ4_NL`, the per-type tile/mma forms, GQA-6 fold, band fetch-ahead/wide, MMQ gate types | TODO |
| B2 | `ggml/src/ggml-cuda/CMakeLists.txt`: the delivery's `FA_QUANTS`-related additions (+6) | TODO |
| B3 | `ggml/src/ggml-hip/CMakeLists.txt` (+26) and `ggml/cmake/common.cmake` (−1/+1): the VGPR/`-mllvm` plumbing | TODO |
| B4 | the 299 instance files → **regenerated** from the ported generator (T-8: never hand-merged) | TODO |

## Method (per file)

1. Take upstream's post-refactor text as the base.
2. Walk the delivery's `919794500..carry` diff for that file hunk by hunk, and place each mechanism from the
   checklist, reading the *delivery's* code as the reference (not from memory).
3. `grep` each relocated symbol back in by name (T-4), and read each region to its closing brace (r385 item 1).
4. Build after each file that a delivery-owned function lives in (r385 item 4).
5. At the end: `preserve.py`, the 134-shape A/B, the correctness matrix, `gate-prefill-logits.sh`, text arms.

## The port's stage plan (branch `rebase-261130/d104-port`, cut from `2ab780e9b`)

`carry` stays at **`2ab780e9b`** (green) until the port builds and passes its instruments.  The port is committed
as stages on `rebase-261130/d104-port`; the ladder's merge (`git merge --no-ff 94a1e4b72` into that branch, with
the finished port tree as the resolution) is the LAST step, so no half-resolved merge is ever left behind.

| stage | scope | state |
|---|---|---|
| **S1 build plumbing** | `ggml/cmake/common.cmake` (`ggml_cuda_fattn_instances` + the delivery's `iq4_nl` in `FA_TYPES` + a `fattn-mma-f16-band-*` glob), `ggml/src/ggml-hip/CMakeLists.txt`, `ggml/src/ggml-cuda/CMakeLists.txt` | **done** |
| **S2 generator** | `generate_cu_files.py`: upstream's typed form + the delivery's extra types and its band/wide/GQA-6 additions | **done for tile/vec** (`c1c1fc5d9`: 81 typed tile pair-TUs, 81 vec, the GQA-6 fold).  ⚠️ **the mma half must be REDONE at S8**: S2 emitted the delivery's runtime-typed generic mma instances (162 + band), which was F-B's *original* reading; the decision has since amended F-B to typed mma, so the generator must emit `DECL_FATTN_MMA_F16_CASE(DKQ, DV, ncols1, ncols2, type_K, type_V)` per `(pair, ncols)` with the delivery's `TYPES_KV` (9 diagonal pairs by default => 189 TUs, the measured +50 %), plus the band variants typed and the fetch-ahead/wide cases as their own typed TUs.  The band/wide/GQA-6 macro bodies are already in the generator and only need the type parameters threaded. |
| **S3 `fattn-common.cuh`** | upstream's typed kernel contract + `launch_fattn`; re-home C1-C6 | **done, parses clean** — `using fattn_kernel_t` with upstream's typed pointers + the delivery's `Q_h2`/`kq_blocks`/derived-mask/native-K,V/partial operands; `launch_fattn` takes `T_K_stride`/`T_V_stride` + the delivery's `force_split`.  322 lines changed, `d4f65d6d0` |
| **S4 `fattn-vec.cuh`** | the delivery's 12-line delta | **done** — upstream's typed parameters + the delivery's extras and `FATTN_KV_NATIVE_NONE`; parses clean through `launch_fattn` |
| **S5 tile family** | `fattn-tile.cuh`/`.cu`: typed cases, GQA-6 fold, the tile loader split, `q_global` | next (2 + 28 regions) |
| **S6 mma family** | `fattn-mma-f16.cuh`: T-30's two-loader, the native-KV arms, the band | next (26 regions) |
| **S7 dispatcher** | `fattn.cu`: `ggml_cuda_get_best_fattn_kernel`, the band predicates, the kv_rows branch | **done** — `type_K,type_V` threaded through `switch_ncols1`/`switch_ncols2` and the delivery's band cases; `f9a18090a` |
| **S8 regenerate + build** | run the generator from `template-instances/` (T-8), then `~/bin/build-llama-rocm` | **done** — `3fffa8fc5` (the generator's mma half redone TYPED: one TU per (pair, ncols1, ncols2) with every head size inside, upstream's grouping) + `25cbe4380` (the tile glob) — `all` build green, 220 fattn TUs at the shipped 9-pair default |
| **S9 instruments** | 134-shape A/B vs the baseline, 7581-case correctness, `gate-prefill-logits.sh`, text arms, `preserve.py` | **done** — two findings, both ruled on: the A/B accepted as measured (option C, `TODO` #403) and `preserve.py` taught to judge FUNCTION + reachability (see "the S9 read") |
| **S10 land** | merge `94a1e4b72` into the port branch with the port tree as the resolution, then move `carry`; records | **done** — `f233a3137` (tree `a460fb0eb` = the port's verified tree, `94a1e4b72` as the second parent); `carry` moved; records in `DECISIONS.md` D104 "LANDED", `LEDGER.md` `A159`, `WORKLOG.md` 261130.027, `COLD-START.md`, `TODO` #403 and `patches/FILE-SET-RETIREMENTS.tsv` |

### The S9 read (2026-11-30, `rebase-261130/d104-port` = `3e234b35a`)

Everything below ran on ONE build of the port tree (`~/bin/build-llama-rocm`, the `all` profile).

**Green.**

* `all` build; `scripts/check-shlib-symbols.sh` — all 24 shared libraries resolve every symbol.
* **`test-backend-ops -o FLASH_ATTN_EXT -b ROCm0`: 7583 OK / 0 FAIL** (`2ab780e9b`'s baseline records the same
  count).  It found three REAL defects on the way, all fixed in `3e234b35a` — read that commit: (1) the launcher
  carried ONE native-read override for both operands where a typed instance's capability is per operand;
  (2) the node's scratch sizing still asked the untyped question, so a mixed f16-q8_0 pair's classic V conversion
  wrote past the allocation (`sentinel mismatch: sent_6`, hsk 64/128/256, nb 35); (3) K/V strides must be BYTES
  (a q4_0 row of head 96 is 54 bytes), so `GGML_ASSERT(nb11 % sizeof(T_K_stride))` fired in three launches.
* `scripts/gate-prefill-logits.sh`: **mean KLD 0.000000, same-top-p 100.000 %** (27B Q8_0, 1 device, f16 KV) — the
  default FA path is bit-identical to the recorded r383 base.
* H0 text arms: 4B Q8_0 1-GPU `-sm layer` **`1c5d32ac537d`**, 35B-A3B Q8_0 2-GPU `-ncmoe 24`
  **`627b2ebd7792`** (both `-sm layer` and `-sm tensor`, i.e. the split does not move it).
* `scripts/check-gpu-faults.sh` over every arm log and the kernel journal: clean.

**Read against — two items, BOTH RULED ON by the maintainer at the landing (see `DECISIONS.md` D104 "LANDED").**

1. **The 134-shape FA perf A/B is not neutral.**  Median of 3 port runs vs
   `fa134-baseline-2ab780e9b.txt` (the port's own run-to-run spread is ~±2 %, so these are outside it):
   **58 shapes faster (>2 %)**, 69 within ±2 %, **6 slower (>2 %)**.  The two coherent losses are both q8_0
   prefill at hsk 256, GQA 8, kv 32768: **nb=2048 26.71 → 29.45 ms (1.10x)** and **nb=1024 13.90 → 15.02 ms
   (1.08x)**, stable across all three runs.  `GGML_CUDA_FA_KV_NATIVE=0` on the same shapes reads 37.0 / 19.5 ms,
   so the native dequant arm is still worth its keep — the loss is INSIDE the typed (q8_0,q8_0) instance's path,
   not a fall back to staging.  The wins are mostly f16 prefill at hsk 256/128 (best 0.801x), which is what
   removing the dead native arms from the f16 instance should buy.  **Not explained, not accepted: the A/B has no
   same-day control build (the baseline is a single run recorded on `2ab780e9b` on an earlier day).
   **RULING: accepted as measured (option C) — recorded with its numbers, and the investigation is the follow-up
   campaign `TODO` #403, whose first step is to record exactly that control build.  Nothing about it blocks the
   hop, and it must not be re-litigated inside a hop.**
2. **`preserve.py` reports 526 lost names.**  `--before c94333133 2ab780e9b --after c94333133 3e234b35a`:
   FA quant instances 261 → 1782 (**261 lost**), files the delivery adds 365 → 1970 (**261 lost**), `#define`s
   158 → 162 (**4 lost**), CLI options 13 → 13 (0), **environment variables 485 → 485 (0 lost)**.  Every lost name
   is the typed-instance RENAME this port exists to make: the delivery's per-(head, type) file names
   (`fattn-mma-f16-instance-ncols1_1-ncols2_8-dkq40-dv40.cu`) are upstream's per-(pair, ncols) names with the
   heads inside, and the four `#define`s are `DECL_FATTN_TILE_CASE_TYPE`, `EXTERN_DECL_FATTN_TILE_CASES`,
   `EXTERN_DECL_FATTN_TILE_CASE_TYPE` and `GGML_CUDA_FATTN_MMA_NATIVE_ARM` (replaced by upstream's
   `DECL_FATTN_TILE_CASE(DKQ, DV, type_K, type_V)` and by the `if constexpr` arms).  No instantiation and no knob
   is gone -- the count rises 261 → 1782 and the 7581-case matrix is green -- but `preserve.py`'s model is a NAME
   SET, so a decided rename still read as a loss.
   **RULING: the tool was taught instead (the maintainer's two halves of the rule).**  `preserve.py` now reads the
   instance surface from the `DECL_*_CASE(...)` CONTENT (`kind:shape[:type_K:type_V]`), proves every tolerated
   rename REACHABLE at BOTH points (the intersection of what the dispatch names and what its host selector can
   return), and treats a kernel that was never reachable at either point as dead weight to REMOVE rather than
   preserve.  The port now reads **PASS: 0 lost, 265 renames proved reachable**; see `DECISIONS.md` D104 "LANDED"
   for the controls.  The ruling also mechanised two findings — **12** `f8_e4m3` tile instances (dead at both
   points) and **864** mixed tile pairs the typed generator emits but the one-type tile select can never choose —
   both queued for removal in `TODO` #403.

## Two structural findings that bound "option 1" (measured from the two trees, S1)

**F-A · The tile family takes upstream's typed instances cheaply, and it is a TU-count REDUCTION.**  The delivery
already instantiates the tile kernel **per K/V type** (`DECL_FATTN_TILE_CASE_TYPE(DKQ, DV, T)`, 120 files = 12
head sizes × 10 types, one type for both K and V because `ggml_cuda_fattn_tile_type(K, V, cc)` picks one).  Upstream
instantiates per (`type_K`, `type_V`) pair with every head size inside the TU — so the ported tile set is
**9 × 9 = 81 TUs** carrying the delivery's 10 types, i.e. *fewer* files than today.  No TU explosion, and the
delivery's kernel needs a second type parameter (K and V can then differ, which upstream's iterator already
expects).

### Measured build cost of the two structures (2026-11-30, this box: 32 cores, ROCm 10.2 gfx120X, `CCACHE_DISABLE=1`, single TU at a time, nothing else running)

Single-TU costs, measured from the existing build's own compile commands (`compile_commands.json`), not estimated:

| TU measured | time | peak RSS |
|---|---|---|
| one delivery **mma** TU (1 head size, 1 ncols shape, the 7 native-KV arms + staged kernel) — hsk 256 | **32.7 s** | 0.50 GB |
| one delivery **mma** TU — hsk 512 (the heaviest head) | **32.4 s** | 0.64 GB |
| one delivery **tile** TU (1 case, 1 type) | **8.5 s** | 0.21 GB |
| one **tile** TU in the ported typed form (**12 head sizes, 1 type pair**) | **68.5 s** | 0.68 GB |
| one **vec** TU (3 cases) | **3.0 s** | 0.19 GB |

Totals at the **shipped `GGML_CUDA_FA_QUANTS` default** (9 diagonal pairs — `q4_0-q4_0 … f8_e4m3-f8_e4m3`, read
from `build-rocm/CMakeCache.txt`, *not* `all`):

| family | today (delivery) | ported (typed tile + typed mma) | delta |
|---|---|---|---|
| tile | 9 pairs × 12 heads = 108 TU × 8.5 s ≈ **918 s** | 9 pair-TUs × 68.5 s ≈ **617 s** | **−33 %** (fewer header parses) |
| mma (runtime-typed, as ported in F-B) | 162 TU × 32.5 s ≈ **5 265 s** | *unchanged* | 0 |
| mma if it were per-pair typed | — | 9 pairs × 21 ncols ≈ 189 TU × ~42 s ≈ **7 900 s** | **+50 %** |
| vec | 81 TU × 3.0 s ≈ **243 s** | 81 × 3.0 ≈ **243 s** | 0 |
| **total, single-core** | ≈ **6 430 s (107 min)** | ≈ **6 690 s (112 min)** with F-B, **8 760 s (146 min)** with typed mma | **+4 %** / **+36 %** |
| **wall at `-j32`** (0.5-0.7 GB/TU ⇒ ~21 GB concurrent, fits the 46 GiB box) | ≈ **3.4 min** | ≈ **3.5 min** / **4.6 min** | **+~10 s** / **+~80 s** |

With `GGML_CUDA_FA_QUANTS=all` (81 pairs): typed mma = 1 701 TU ≈ **20 h** single-core, today's runtime-typed mma at
`all` = 9 × 162 = 1 458 TU × 32.5 s ≈ **13 h** — i.e. `all` is ~1.5× either way, and **`all` is already a 13-hour
configuration today**, so it is not a cost the typing introduces.

**Correction to F-B's earlier wording (mine, from the S1 commit).**  I wrote that per-pair mma instances would be
"~1700 TUs, ~100× the compile volume".  The count is right for `all` and the **multiplier is not**: at constant
type support the typed form is only **~1.2-1.6×** the mma compile volume (≈ +1.5 min of wall time at the shipped
default, ≈ +5 min at `all`), because today's TU already instantiates seven native-KV loader arms where a typed TU
instantiates ten head sizes of one pair.  **So compile time is NOT the reason to keep the runtime mma dispatch** —
the reasons are (a) T-30's fidelity: the typed form moves the loader specialisation boundary, which is the exact
thing the delivery's `__noinline__` split protects and which the 134-shape A/B must read, and (b) effort: the
delivery's native BF16/quantized staging arms would each have to be re-expressed as typed specialisations.  Per-pair
typed mma is therefore **affordable** and remains a live option; it is a correctness-risk/effort trade, not a build
cost one.

**F-B (amended 2026-11-30) · The mma family's instance form is a *compile-cost* choice, not a fidelity choice — and
the maintainer's priority settles it in favour of upstream's typed form.**  The delivery's mma kernel is **one
instantiation per `(DKQ, DV, ncols1, ncols2, …)`** that handles *every* K/V type at run time:
`flash_attn_ext_f16_load_tile` branches on `ggml_cuda_fattn_kv_native_type(K)` / `(V)` and calls
`flash_attn_ext_f16_load_tile_native<GGML_TYPE_Q8_0|Q4_0|Q4_1|Q5_0|Q5_1|IQ4_NL>` or `_bf16`, else the staged F16
path (`GGML_CUDA_FATTN_MMA_NATIVE_ARM`).  That is why the tree has 162 generic `…-dkqNN-dvNN[-type].cu` files
instead of 21 typed ones, and why the native arm chain duplicates the WMMA kernel once per KV type inside each TU.

The measured cost of the two forms (table below) is **+50 % on the mma family, ≈ +1.6 min wall on a full cold build
(24 cores), ≈ +1.8 min per edit of `fattn-mma-f16.cuh`** — so the runtime dispatch buys **compile time, not
fidelity**, and compile time is explicitly not a constraint (`DECISIONS.md` §"D104 — the maintainer's priority").
**So the mma family is converted to typed instances as well**, with the delivery's behaviour inside the typed form:
one instantiation per `(DKQ, DV, ncols1, ncols2, type_K, type_V, band_wide, …)`;
`flash_attn_ext_f16_load_tile_native<T_src, …>` / `_bf16` become specialisations of upstream's
`flash_attn_load_tile_impl` matrix instead of runtime arms; **T-30's two-instantiation loader is preserved** (dense
arm inline and select-free, rows arm `__noinline__`, both as `T_K`/`T_V` specialisations); the band's
fetch-ahead/wide variants become typed cases of their own.  The runtime-dispatch variant is the documented
**revert point** if the 134-shape A/B or the correctness matrix reads against.

## Verification so far (and one method note)

`preserve.py` and the op matrix need the whole set, so until S8 the check is narrower and cheaper: **compile the
headers themselves** with this build's own flags (`compile_commands.json`), via one-TU probes:

* `#include "fattn-common.cuh"` → compiles clean (it caught the duplicate `launch_params` that the 3-way left
  behind: upstream's copy of the main launch survived next to the delivery's — the **r385 item-1** class, found by
  the compiler rather than by reading);
* `#include "fattn-vec.cuh"` → compiles clean, which also instantiates `launch_fattn<…>` and therefore checks the
  new typed contract end to end for that family.

⚠️ **Method trap hit here (worth recording):** a batch of `str.replace()` edits applied to a file written from
upstream's text can **silently no-op** when the pattern differs by a space — `fattn-vec.cuh` was briefly committed
with the delivery's extras but *without* its `launch_fattn` selector because two replacements had not matched and
nothing asserted.  Every replacement in this port now carries an `assert` and is re-grepped; a `git diff --stat`
that is smaller than expected is a signal, not a rounding difference.

## S11 — the owed follow-up (`TODO` #403): CLOSED (2026-12-06, records-only)

The S9 read's owed item ("the 134-shape A/B has no same-day control build, so the `q8_0` loss is unexplained") is
discharged.  Both trees were rebuilt on one day in the one warm source path and the matrix run **alternated A/B x3**:
the control reads this file's 2026-11-30 baseline back at 124/133 shapes within ±2 %, so the baseline was sound, and
the loss is real and unchanged (`q8_0` hsk 256 GQA 8 kv 32768: `nb=1024` 1.082x, `nb=2048` 1.101x, <1 % spread over
focused reruns).  It is localised to the **generated code at the 256-VGPR cap** — same kernel instance, grid,
workgroup, VGPR, LDS, config row and `parallel_blocks`, and the port spills *less* — so the loader-placement and
occupancy candidates above are refuted and no knob can reach it.  The dead instance sets the S9 read queued for
removal are re-scoped in the same record: only the **tile** family is dead (the mma/vec mixed and `f8_e4m3` pairs are
reachable), the cost is build-time only, and the removal is **decided not to be done** this round because it needs a
tile-specific define split whose failure mode is a silent F16 tile fallback.

Record and evidence: [`Q8-PREFILL-FOLLOWUP.md`](Q8-PREFILL-FOLLOWUP.md), `fa134-ab-261206.tsv`, `WORKLOG.md`
261206.006, `INVARIANTS.md` r442-wip.
