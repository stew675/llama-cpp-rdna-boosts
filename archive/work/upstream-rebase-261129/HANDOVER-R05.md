# HANDOVER — R05 (block 05) of the r383 upstream re-base — self-contained resume document

**Read this file only. It is complete on its own.**  Campaign directory:
`~/llama-cpp-rdna-boosts/wip/upstream-rebase-261129/`.  Written 2026-11-29 at the end of a session that
landed R00–R04 and **8 of R05's 12 files**; the mma kernel, one helper, the GQA-6 fold and the verification
ladder remain.

The sibling files in this directory are still valid and are the *detail* for what this document summarises:
`RUNGS.md` (per-rung ledger + the R05 conflict-by-conflict table), `DECISIONS.md` (the decision register
D1–D13), `COLD-START.md` (one screen), `HANDOVER.md` (the R00–R04 handover).  **Where this file and an older
one disagree, this file wins** (it is newer).  If you need the per-rung engineering reasoning for R00–R04,
read `RUNGS.md` §§R00–R04.

---

## 0. What this campaign is, in one paragraph

The delivery (`~/llama-cpp-rdna-boosts/patches/`, 19 blocks, fork point `919794500`) is being **re-based onto
upstream `db1165480`** (247 upstream commits) as a **ladder: one `git cherry-pick` per block** onto branch
**`rebase-r383`** in `~/llama.cpp`, each rung resolved by hand, built and coherence-checked before the next.
Target revision is **r383**.  R00–R04 (blocks 00–04) are landed and green.  **R05 (block 05: the FA band,
native quantized K/V, the derived kq mask, the padded GQA-6 fold) is in progress.**  Nothing in `patches/`,
`release.json`, `rdna-boosts-all.patch`, the fork or `optional/` is touched until the final rung (R18).

---

## 1. Exact state — verify this first

```bash
cd ~/llama.cpp && git status --short && git branch --show-current && git log --oneline -6
git branch -v --list 'wip-r05*'
```

Expect: **clean worktree**, branch **`rebase-r383`**, tip **`511b7a360`** (R04), **five** commits on
`db1165480`, and a second branch **`wip-r05-port` at `cc2536fc4`** whose parent is `511b7a360`.

| rung | block | commit | state |
|---|---|---|---|
| R00 | 00 foundation | `c147e520d` | DONE |
| R01 | 01 all-reduce | `7291568bd` | DONE |
| R02 | 02 adaptive MTP | `ab0f471aa` | DONE |
| R03 | 03 chunked GDN | `160543524` | DONE (D4 open at R18) |
| R04 | 04 BF16 KV / native BF16 tile FA | `511b7a360` | DONE |
| — | — | `wip-r05-port` = `cc2536fc4` | **R05 partial: 8 of 12 files ported** |

| item | value |
|---|---|
| build | `cd ~/llama.cpp && ~/bin/build-llama-rocm` → `build-rocm`, ROCm 10.2.0, gfx1201, VMM **on** |
| fast loop | `cmake --build ~/llama.cpp/build-rocm --target llama-cli llama-bench -j 16` (~10 s warm; ccache is on) |
| per-rung binaries | `~/llama.cpp/build-rocm/bin-r03`, `bin-r04`; shipping references `bin-r381`, `bin-r382` |
| coherence reference | **`100 chars sha=1c5d32ac537d`** — `Qwen3.5-4B-Q8_0`, **1 GPU**, `-sm layer`, `--seed 42 --temp 0 -n 20` |
| model | `/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf` |
| FA instance set in the CMake **cache** | `q4_0-q4_0;q4_1-q4_1;q5_0-q5_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;f8_e4m3-f8_e4m3` — **no `iq4_nl-iq4_nl`** (see trap 1) |
| delivery repo | clean; campaign record committed (top: `1ca3b3df`) |

---

## 2. Resume procedure — exact commands

```bash
# 1. verify §1, then start the rung and restore the ported tree
cd ~/llama.cpp
git cherry-pick 015b1fb31            # will conflict again; that is expected
git checkout wip-r05-port -- .       # the 8 resolved files + the WIP versions of the rest
git add -A
git status --short                   # expect the cherry-pick's file set, staged
```

From here you are exactly where the last session stopped: `fattn-mma-f16.cuh` still carries **25 conflict
markers**, everything else is resolved.  Do §4, then §5, then §6.

When the tree builds and verifies: `git cherry-pick --continue` (keeps block 05's message and authorship),
then `git tag`/log nothing — just continue to R06 per `RUNGS.md`'s ladder table.

**Do not** `git cherry-pick --abort` after restoring: `wip-r05-port` would be your only copy.  If you need to
start over, the safe reset is `git cherry-pick --abort && git checkout -- . && git clean -fdq
ggml/src/ggml-cuda/template-instances ggml/src/ggml-cuda/fattn-rdna.cuh
ggml/src/ggml-cuda/fattn-tile-gqa6-fold.cuh` (both repos then match §1), and re-run §2.

---

## 3. The design decisions that bind R05 (do not relitigate)

Full text: `DECISIONS.md`.  Summary — these were all answered by the maintainer on 2026-11-29:

| id | ruling |
|---|---|
| **D1 / D1a** | the delivery's FA additions are re-ported onto **upstream's typed loader**; the delivery's pre-refactor kernel text is never merged.  **Native BF16 arithmetic is a correctness requirement** (8-bit exponent) — never narrow BF16 K/V to F16 on hardware with `v_dot2_f32_bf16`. |
| **D11** | **keep the delivery's instantiation structure**: for the **mma**, one *untyped* TU per (head, ncols1, ncols2) whose case function dispatches on the runtime K/V pair; do not multiply the mma TUs by the pair count.  The typed-vs-untyped *model* question is `TODO` **#396**, a campaign **after** r383 — not this rung's business. |
| **D12** | **`GGML_MAX_SRC` 10 → 11 is DONE** (delivery change, in `wip-r05-port`): the derived kq mask owns **`src[8]/src[9]/src[10]`**, upstream's indexed bias keeps `src[6]/src[7]`, `sizeof(ggml_tensor)` 336 → 352 via `padding[16]`, hexagon's `HTP_OP_MAX_INPUTS` bumped.  Do **not** re-share slots. |
| **D13** | **closed, non-issue**: RDNA2 has no native BF16 (`V_DOT2_F32_BF16_AVAILABLE` covers gfx110x/gfx115x/gfx120x only; `bf16_mma_hardware_available()` is `cc >= RDNA3`), so on RDNA2 — the only arch where `GGML_CUDA_FATTN_TILE_Q_GLOBAL` is 1 — a BF16 cache takes the F16 tile instance and `use_bf16` is always false.  The `!use_bf16` guard in the `q_global` path is kept as a local invariant, with a comment. |
| **D4** | keep the GDN replay/snapshot **union** through the climb; the A/B at **R18** decides (snapshot wins → keep union + make snapshot default; replay wins → drop snapshot, zero tombstones). |
| **GQA-6 fold** | confirmed **kept**, and re-expressed as a dedicated compile-time `gqa6_fold` instantiation in its own TU instead of a 1200-line kernel copy. |

The general rule from `AGENTS.md` still stands: **stop and ask before deleting delivery code, adding or
renumbering a block, or changing a delivery default**; a green gate is not approval.

---

## 4. What is already ported (the 8 resolved files) — what exists, and why

The ported tree is `wip-r05-port`.  Landing on it, these are the shapes the remaining work must fit:

**`ggml/src/ggml-cuda/fattn-common.cuh`** — upstream's `launch_fattn` with the delivery's additions grafted
on:

* the kernel ABI is upstream's `fattn_kernel_t` **plus** `const char * Q_h2` (after `Q`), `const uint32_t *
  kq_blocks` (after `KV_rows`) and `cell_pos/tok_lo/tok_hi` (after the strides, before
  `fattn_indexed_bias`).  **There is no `kv_native_K/V` argument** — the K/V type is a compile-time template
  parameter in this tree (D1), and `GGML_CUDA_FA_KV_NATIVE` is a *dispatch* decision made in `fattn.cu`.
* `ggml_cuda_fattn_kv_dtype<type>()` now returns `block_q4_0/q4_1/q5_0/q5_1/q8_0/iq4_nl` for the quantized
  types; `ggml_cuda_fattn_kv_is_quant<type>()`; `ggml_cuda_fattn_kv_block_elems<T>()`;
  `ggml_cuda_fattn_kv_advance<T>(el)` (pair advance for 2-byte sources, whole-block advance for quantized).
* **the dequantizing tile loaders**: `flash_attn_load_tile_quant<TYPE,…>` + six
  `flash_attn_load_tile_impl<…, block_qNN, T_dst>` specialisations (`half2` and `float`), driven by the file's
  own `dequantize_V_*<T,ne>` helpers.  A quantized operand's row stride is **bytes** (its `T_K_stride` is
  `char`) because head 40/72/112 rows are not a whole number of blocks.
* `launch_fattn` gained `bool force_split` (only the fold sets it) and `bool q_h2` (wide tile kernels), and
  classifies the `kq_blocks` bitmap (`flash_attn_kq_derived_blocks` for the derived path,
  `flash_attn_mask_to_KV_blocks` for the packed path — both already present).
* `ggml_cuda_flash_attn_ext_has_mask()` reads `src[3] || src[5] || src[8]` (D12 slots).

**`ggml/src/ggml-cuda/fattn-tile.cuh`** — rebuilt from upstream's file: `kq_derived_t derived` threaded
through `flash_attn_tile_iter` (the derived branch is `if (cell_pos)` in the mask application, hoisted out of
the i-loop), the `kq_blocks` group skip (`kq_group_skip` lambda) in both main-loop branches plus the RDNA2
checked tail, `Q_h2`/`q_global` (RDNA2-only macro, `!use_bf16` guard), `T_KS`/`T_VS` byte strides for
quantized operands, and the `q_h2` launch argument computed as
`GGML_CUDA_FATTN_TILE_Q_GLOBAL && DKQ <= 256 && cols_per_block >= 64 && type_K != GGML_TYPE_BF16`.

**`fattn-tile.cu`** — upstream's `switch_head_size<type_K,type_V>` + a runtime same-type dispatch from
`ggml_cuda_fattn_tile_type()` (bf16 / q8_0 / q4_0 / q4_1 / q5_0 / q5_1 / iq4_nl, F16 fallback).

**`fattn.cu`** — `get_ncols2()` carries the delivery's split-aware policy (`tensor_parallel`,
`GGML_CUDA_FA_RDNA4_GQA_STOCK`); `switch_ncols2` carries the band branches (128-dim and 256-dim, including the
band's own `band_wide` geometry) ahead of the generic rule; the chooser carries the per-arch WMMA head caps +
the band; `get_alloc_size` takes the tile pair from `ggml_cuda_fattn_tile_type` and the mma pair from
**`ggml_cuda_fattn_mma_kv_type(K, V)` — which does not exist yet** (§5.1).

**`fattn-vec.cuh`** — signature union only (the vec kernel implements neither compact mask form).

**`generate_cu_files.py`** — `TYPES_KV` + IQ4_NL, `TYPES_KV_TILE_PAIRS` = the **9 same-type pairs**,
`TYPES_KV_MMA = [F16]` (the mma TU is untyped), plus the 4 band TUs (2 fetch-ahead, 1 band-wide, 1 band-wide fetch-ahead) and the GQA-6 fold TU.
Regenerated: **391 files** (108 tile, 158 mma-instance, 81 vec, 4 band — 2 fetch-ahead + 1 band-wide + 1 band-wide fetch-ahead — 1 fold, 23 mmq, 16 mmf).
`ggml_cmake/common.cmake` keeps the delivery's `ggml_cuda_fattn_vec_instances()` (vec only, `FA_TYPES` with
`iq4_nl`) and both backend `CMakeLists.txt` glob `fattn-tile*.cu` + `fattn-mma*.cu`.

**Plumbing** — `ggml.h` (union of indexed bias + `ggml_set_fa_tensor_parallel` + `ggml_flash_attn_ext_add_kq_derived`,
`GGML_MAX_SRC` 11), `ggml.c` (derived setter on `src[8..10]`), `ggml-cpu/ops.cpp` (bias + derived in both mask
sites), `llama-cparams.h`, `llama-graph.{h,cpp}` (`build_attn_inp_kq_mask` is a graph-context member with
`allow_derived` then `force_f16`; the lid site passes `(false, true)`), `llama-context.cpp` (the three delivery
blocks), `fattn-rdna.cuh` (627 lines, added clean: `ggml_cuda_fattn_tile_type`, the KV-native predicates, the
band predicates/`ncols1`, `FATTN_KV_NATIVE_*`), `fattn-tile-gqa6-fold.cuh` (1233 lines, added clean — still the
old **copy**, §5.2).

---

## 5. The remaining work, in order

### 5.1 `ggml_cuda_fattn_mma_kv_type(K, V)` — in `fattn-rdna.cuh` (small, do it first)

`fattn.cu`'s `get_alloc_size` already calls it, so nothing links until it exists.  It mirrors
`ggml_cuda_fattn_tile_type` (same file) for the mma path:

```cpp
// The mma instance's K/V pair: the native arm when the policy allows the SAME type on both operands,
// else F16 (the launcher then stages an F16 copy).  The dispatch (…_case) and the allocator both ask it.
static inline ggml_type ggml_cuda_fattn_mma_kv_type(const ggml_tensor * K, const ggml_tensor * V) {
    const int t = ggml_cuda_fattn_kv_native_type(K);          // already consults GGML_CUDA_FA_KV_NATIVE
    if (t == FATTN_KV_NATIVE_NONE || t != ggml_cuda_fattn_kv_native_type(V)) {
        return GGML_TYPE_F16;
    }
    return ggml_cuda_fattn_native_ggml_type(t);
}
```

(`ggml_cuda_fattn_kv_native_type` and `ggml_cuda_fattn_native_ggml_type` are in the same file and already
return `NONE`/`F16` when the policy is off.)

### 5.2 `fattn-mma-f16.cuh` — the 25 conflicts

**Direction: the delivery's file is the base, not upstream's.**  Why that is now known and safe: across the
whole 247-commit re-base **only two upstream commits touched this file** —

```bash
git log --oneline 919794500..db1165480 -- ggml/src/ggml-cuda/fattn-mma-f16.cuh
2a335259c  Flash attention with indexed bias            # 5 insertions / 3 deletions here
94a1e4b72  CUDA: refactor & deduplicate FA data loading  # 400 lines: delete the loader family, thread T_K/T_V
```

— so R05 is a **two-delta port onto a file that already carries the band geometry, the tuned RDNA config rows,
the derived mask and the `kq_blocks` skip, all verified at r382**.  (The delivery's *pre*-block-05 tree is
`a81c2620b`; `git diff a81c2620b 015b1fb31 -- <file>` is the block-05 delta for any file.)

The conflict table — resolve in this order, and re-check your work with
`grep -c '^<<<<<<<' ggml/src/ggml-cuda/fattn-mma-f16.cuh` (0 when done):

| # (1-based, top of file first) | what it is | resolution |
|---|---|---|
| 1 (~541) | the delivery's loader family (`flash_attn_ext_f16_load_tile_native`, `…_bf16`, `…_impl`, `…_rows`, `…_tile`), 338 lines | **delete** — `94a1e4b72` replaced it with the shared typed `flash_attn_load_tile`; quantized/bf16 are now dtype + `_impl` specialisations, already in the ported `fattn-common.cuh` |
| 2, 7, 9–13 | template parameter lists of `flash_attn_ext_f16_iter`, `…_process_tile`, `flash_attn_ext_f16` | **union**: HEAD's `typename T_K, typename T_V` **and** the delivery's `bool band_fetch_ahead = false, bool band_wide = false` |
| 3, 5 | plain K/V tile loads | **take HEAD** — `flash_attn_load_tile<…, T_K, half2>` with the typed source; the delivery's `kv_native.*` arguments have no meaning now |
| **4, 6, 8** | the K/V loads **interleaved with the band ring staging** (`flash_attn_ext_f16_band_stage`, `band_advance`, `band_q8`) | **the only piece that needs invention.**  Union: HEAD's `flash_attn_load_tile<warp_size, nwarps, I, J, stride_tile, use_cp_async, oob_check, use_sparse, KV_indirection, swz, T_K, half2>` call **plus** the delivery's `if constexpr (band_fetch) { if (band_q8) { … band_stage … } }` branch, with `flash_attn_ext_f16_band_stage` re-expressed as a `flash_attn_load_tile` into `band_ring[s % band_depth]` (its `kv.Q`/`kv.stride_K` become the typed `K`/`stride_K`, and its element offset goes through `ggml_cuda_fattn_kv_advance<T_K>`) |
| 14 | kernel signature tail | HEAD's (`s31/s32/s33`, `const fattn_indexed_bias bias`, `GGML_UNUSED(bias)`) **+** the delivery's `cell_pos_ptr/tok_lo_ptr/tok_hi_ptr`; **drop `kv_native_K/V`** |
| 15, 17 | `V_h2` and the `fattn_kv_native_t kv_native` local | **take HEAD** (`const T_V * V_h2 = …`); delete the `kv_native` struct |
| 16, 18 | `process_tile` call sites | **union**: HEAD's typed args + the delivery's `kq_blocks_tile`, `derived`, `stride_Q1/stride_Q2/stride_K/stride_mask` |
| 19, 25 | the case function + `DECL_FATTN_MMA_F16_CASE` / band macros | the **D11 untyped dispatch**: rename the typed body to `…_case_typed<DKQ,DV,ncols1,ncols2, type_K, type_V, band_wide>` and add a `…_case<DKQ,DV,ncols1,ncols2, band_wide=false>` that switches on `ggml_cuda_fattn_mma_kv_type(dst->src[1], dst->src[2])` and calls it (Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL/BF16 arms + the F16 default).  `DECL_FATTN_MMA_F16_CASE(DKQ,DV,ncols1,ncols2)` then instantiates **the dispatcher** |
| 20–23 | `flash_attn_ext_f16<…>` instantiation argument lists + the band fetch-ahead kernel selection | **union**: HEAD's list + `band_fetch_ahead, band_wide` |
| 24 | `launch_fattn` arguments | **take HEAD's typed call** (`<DV, ncols1, ncols2, T_K, T_V>`, `async_kv_preload`); drop `FATTN_KV_NATIVE_PER_OPERAND` |

Cross-checks the last session used and you should keep: the mma kernel never receives an indexed bias
(`GGML_UNUSED(bias)` — a biased op is never dispatched to mma), and `Q_h2` is unused here (the mma reads Q as
`float2`), so `launch_fattn`'s `q_h2` argument stays false for every mma call site.

### 5.3 `fattn-tile-gqa6-fold.cuh` — re-express as an instantiation

Replace the 1233-line copy with the **dedicated `gqa6_fold` instantiation** of the ported tile kernel (the
maintainer confirmed this on 2026-11-29): add `bool gqa6_fold = false` to `flash_attn_tile`'s template list
(its own TU only — that is why the ordinary instances' VGPR allocation cannot move, which was the copy's
reason to exist, `INVARIANTS.md` r376), keep the one-shot `-lv 4` INFO census, keep the `force_split`
argument (`launch_fattn`'s `forced_parallel_blocks`, already ported), and keep
`DECL_FATTN_TILE_GQA6_FOLD_CASE()` as the generated TU's entry point (the generator already emits
`fattn-tile-gqa6-fold-dkq256-dv256-q8_0.cu`, HIP-only).  Gate 50 (`scripts/gate-gqa6-fold.sh`) is the oracle:
census fires by default on RDNA3_0 and is absent on RDNA4; both text arms identical.

### 5.4 Generate, build, verify

```bash
cd ~/llama.cpp/ggml/src/ggml-cuda/template-instances && python3 generate_cu_files.py   # 391 files
cd ~/llama.cpp && git status --short | head            # only the intended new/removed instances
```

**Trap 1 — the FA_QUANTS cache.**  `ggml/CMakeLists.txt`'s default now names `iq4_nl-iq4_nl`, but
`build-rocm/CMakeCache.txt` was configured before that and a `CACHE STRING` does not update itself, so
configure will fail (`FlashAttention template instance "…fattn-vec-instance-iq4_nl-iq4_nl.cu" does not
exist` style) or silently keep the old set.  Fix it **once**, either way:

```bash
# a) let the build script pass it for this build (the cache then keeps it)
EXTRA_CMAKE_FLAGS='-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q4_1-q4_1;q5_0-q5_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3' \
  ~/bin/build-llama-rocm
# b) or edit the cache entry in place
sed -i 's|^GGML_CUDA_FA_QUANTS:STRING=.*|GGML_CUDA_FA_QUANTS:STRING=q4_0-q4_0;q4_1-q4_1;q5_0-q5_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3|' \
  ~/llama.cpp/build-rocm/CMakeCache.txt
```

Then `~/bin/build-llama-rocm` (first R05 build is a large cold build: the tile instances went from 24 to 108
and the mma TUs gain the per-pair kernels; expect tens of minutes, ccache absorbs later runs).

**Trap 2 — the `--version` stamp is the HEAD at configure time.**  Build while the cherry-pick is still in
progress and the binary says the previous commit.  `git cherry-pick --continue` first, then rebuild (warm,
seconds) before snapshotting a `bin-rNN`.

**Verification ladder for R05** (all of it, in this order):

```bash
B=~/llama.cpp/build-rocm/bin
M=/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf

# 1. coherence, F16 KV — the rung's primary text oracle
HIP_VISIBLE_DEVICES=0 timeout 300 $B/llama-cli -m $M -ngl 99 -sm layer -p "The capital of France is" \
  -n 20 --seed 42 --temp 0 --no-display-prompt --single-turn 2>&1 | tee /tmp/r05-f16.log
python3 ~/llama-cpp-rdna-boosts/scripts/extract-generated.py /tmp/r05-f16.log   # expect 100 chars sha=1c5d32ac537d

# 2. the same at BF16 KV (D1a) and at the native quantized pairs (block 05's whole point)
#    add: -ctk bf16 -ctv bf16      |      -ctk q8_0 -ctv q8_0      |      -ctk iq4_nl -ctv iq4_nl

# 3. the FA op matrix (the FA oracle) — full first, then filtered if it is too slow
timeout 3000 $B/test-backend-ops -o FLASH_ATTN_EXT

# 4. block 05 is a PREFILL KERNEL change: the prefill-logit KLD gate is mandatory
cd ~/llama-cpp-rdna-boosts && ./scripts/gate-prefill-logits.sh

# 5. the fold (gate 50)
./scripts/gate-gqa6-fold.sh            # --record-base first on a pre-change tree if no base exists

# 6. A/B against the previous rung (same config, same base) — NOT against bin-r382 (247 commits behind)
#    pp2048/tg128, -r 3, sequential, one GPU:
timeout 1800 $B/llama-bench -m $M -ngl 99 -sm layer -p 2048 -n 128 -r 3

# 7. snapshot
cp -a ~/llama.cpp/build-rocm/bin ~/llama.cpp/build-rocm/bin-r05
```

Then: `git cherry-pick --continue`; update `RUNGS.md`'s ledger row + section for R05; commit the campaign
record in the delivery repo; move on to **R06 (block 06, `e36c79674`, the MMB)** per `RUNGS.md`'s ladder table
(R06–R18 with their commits and decisions: R06/R07 → D8, R08 → D2/D9/D10, R09 → D7, R10 → D2, R11 → D3,
R18 → D4/D6).

---

## 6. Traps that have bitten this campaign (read before typing)

1. **The FA_QUANTS cache** does not follow `ggml/CMakeLists.txt` — see §5.4 Trap 1.
2. **Auto-merged hunks can be semantically wrong.**  R03's `gated_delta_net.cu` read op param 1 as both
   `n_rs_batch` and `n_pend`; R04's tile launcher passed `need_f16=true` for a BF16 instance.  Read every
   auto-merged hunk in a file **both** sides touched, not just the `<<<<<<<` regions.
3. **`git checkout --ours` during a cherry-pick updates the worktree but not the index** — `git add` the file
   or it stays `UU`.
4. **GPU faults write `gpucore.*.gpu` into the cwd** (170 MB).  Always `git status --short` before
   `git add`/commit and `rm` them.
5. **`generate_cu_files.py` is manual and its output is committed.**  Run it from
   `ggml/src/ggml-cuda/template-instances/`; only the intended files may appear in `git status`.
6. **The pristine `db1165480` build hangs** (the r328 campaign's VMM base blocker: VMM on, an address reserve
   before `cuMemCreate`).  Block 00's revert is what makes every rung run.  Do **not** use
   `~/llama-pristine-r383`'s `build-rocm` as a GPU baseline (it is VMM-on and hangs); a pristine oracle needs
   its own `-DGGML_HIP_NO_VMM=ON` build dir.
7. **`~/llama-scratch` is unrelated WIP** (detached `3a4a96b61`, 23 uncommitted files) — do not touch it.
8. **Pin `HIP_VISIBLE_DEVICES` on every multi-device arm** (the 9950X3D iGPU gfx1036 is enumerated and the
   gfx1201-only build aborts with `ROCm error: invalid kernel file`); `0,2` = the x8 pair, `0,1,2` = all three.
9. **`llama-cli` needs `--single-turn`** (plus `--no-display-prompt`), everything blocking goes inside
   `timeout`, and **`-lv` is chosen by the arm**: a text/hash arm takes **no `-lv` at all**, a
   census/mechanism arm takes **`-lv 4`**.  `-lv 3` corrupts a hash and still hides the ggml censuses.
10. **Never run benchmarks in parallel**, and size `-t` so the GPU IRQ cores stay free.
11. **A fresh-process comparison needs `ROCBLAS_USE_HIPBLASLT=0`** on that run only (hipBLASLt keeps a
    per-start solution container; without it every fresh-process comparison is a coin flip).
12. **Throughput is not a correctness signal**, and a uniform prefill shift is invisible to text — that is
    what `gate-prefill-logits.sh` is for.
13. **Large artifacts must not go in `/tmp`** (tmpfs here): prefill-logit bases and KLD files go to
    `~/.cache/rdna-boosts/gates` (the gate's default; it refuses a tmpfs base).

---

## 7. Path index

| path | what |
|---|---|
| `~/llama.cpp` | the ladder checkout, branch `rebase-r383` (never commit to its `master`, the pristine snapshot) |
| `~/llama.cpp/build-rocm` | the ladder build (`~/bin/build-llama-rocm`), `bin-rNN` snapshots inside `bin/` |
| `~/llama-cpp-rdna-boosts` | the delivery repo (policy `AGENTS.md`, records, `scripts/`, `patches/` — untouched until R18) |
| `~/llama-cpp-rdna-boosts/wip/upstream-rebase-261129/` | this campaign: `HANDOVER-R05.md` (this file), `RUNGS.md`, `DECISIONS.md`, `COLD-START.md`, `HANDOVER.md`, `probe-*.py` |
| `~/llama-cpp-rdna-boosts/scripts/` | `extract-generated.py`, `gate-prefill-logits.sh`, `gate-gqa6-fold.sh`, `apply-all.sh`, `make-patches.sh`, `make-release.sh`, `validate-set.sh`, `check-rung-file-sets.py` (the last three are R18 work) |
| `/llm/models/` | local models (`Qwen3.5/4B/Q8_0/…`, `Qwen3.8/27B/…`, `Qwen3.6/35B-A3B/Q8_0/…`, the Gemma4 tree) |
| `~/.cache/rdna-boosts/gates` | gate bases (never `/tmp`) |

---

## 8. The final-rung obligations (R18) — context only, do not start

1. **D4 A/B** (GDN replay vs the snapshot fallback) on the delivery's own MTP/rollback shapes + the
   chunked-prefill arms; apply the D4 rule verbatim and record it in `RUNGS.md` §R18 + `WORKLOG.md` (the
   default flip, if snapshot wins, is part of the same change).
2. **D6 / `0300`**: decide whether upstream's single-device TP fix makes `-sm relaxed-tensor` unnecessary.
3. **Re-cut the blocks from the ladder** (squash rung repairs into their owning blocks), regenerate
   `patches/` (`scripts/make-patches.sh`, then `make-release.sh` from a canonical fork at `db1165480`; never
   hand-edit), `release.json`, `rdna-boosts-all.patch`.
4. **File-set reconciliation** per rung and on the whole set: `scripts/check-rung-file-sets.py --rung NNNN
   --new-chain ~/llama.cpp --new-base db1165480`; a deliberate retirement is a row in
   `patches/FILE-SET-RETIREMENTS.tsv`.  R05 changes the instance *filenames* (upstream's typed naming) and
   raises `GGML_MAX_SRC` — both need their decision rows/notes.
5. **Re-cut `optional/0100` and `optional/0101`** against the new default tree, then
   `scripts/gate-optional-build.sh` (gate 47 — check 8 only proves they *apply*).
6. **Regenerate the three generated docs** (`tools/{cli,completion,server}/README.md`) via
   `scripts/check-gen-docs.sh`; block 16 owns the fold.
7. **The full gate ladder** per `MANIFESTS.md`, then `scripts/fork-refresh.sh --build --gates --push` and the
   off-host container build + `--verify-only`.
8. `WORKLOG.md` entry (top), `INVARIANTS.md` amendments, `patches/README.md` block notes, `CAMPAIGNS.md`
   (move this campaign to `archive/work/`), and a **zero-tombstone** cleanup of anything the climb orphaned.
9. **`TODO` #396** (the FA instantiation-structure campaign) starts *after* the release, not before.
