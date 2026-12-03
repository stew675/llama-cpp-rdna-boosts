# HANDOVER — r383 upstream re-base, after R04 (2026-11-29)

> **SUPERSEDED FOR THE NEXT SESSION — read [`HANDOVER-R05.md`](HANDOVER-R05.md) instead.**  It is
> self-contained (state, resume commands, the R05 design already landed, the mma conflict table, the build
> traps and the verification ladder).  This file remains the detail for R00–R04.

**Read this file, then `COLD-START.md` (short state), `RUNGS.md` (per-rung record + resolutions) and
`DECISIONS.md` (the register).**  This file is the detailed handover; `COLD-START.md` is the one-screen
resume card.  Campaign dir: `~/llama-cpp-rdna-boosts/wip/upstream-rebase-261129/`.

---

## §0 One paragraph

The delivery's 19-block patch set (`patches/`, `release.json` base `919794500`) is being **re-based onto
upstream `db1165480`** (247 upstream commits, 1270 files, +122 762 / −44 021) as a **ladder**: one
`git cherry-pick` per block onto branch **`rebase-r383`** in `~/llama.cpp`, each resolved by hand, built, and
coherence-checked before the next.  **R00–R04 (blocks 00–04) are landed and green.**  Next is **R05 (block 05:
native quantized K/V tile, FA band, derived kq mask, GQA-6 fold)** — a re-port onto upstream's typed FA loader,
the same shape as R04.  Target revision **r383**.  **Nothing in `patches/`, `release.json`,
`rdna-boosts-all.patch`, the fork or `optional/` is touched until the final rung (R18).**

---

## §1 Exact state — verify this first

```bash
cd ~/llama.cpp && git status --short && git branch --show-current && git log --oneline -6
```

Expect: **clean**, branch **`rebase-r383`**, five commits on `db1165480`, tip **`511b7a360`**.  A branch
**`wip-r05-port`** also exists: it holds the R05 port's resolved files (R05 is in progress, see §5 and
`RUNGS.md` §R05):

| rung | block | commit | notes |
|---|---|---|---|
| R00 | 00 foundation | `c147e520d` | 5 conflicts; upstream's `SPLIT_AXIS_UNKNOWN` adopted (D6); `MUL_MAT_ID` 1097/1097 |
| R01 | 01 all-reduce | `7291568bd` | clean apply; 3-GPU tensor text identical |
| R02 | 02 adaptive MTP | `ab0f471aa` | unions (`rs_replay` + `n_rs_batch`, both tests) |
| R03 | 03 chunked GDN | `160543524` | 16 files/23 regions; replay/snapshot union (D4); GDN op matrix PASS |
| R04 | 04 BF16 KV / native BF16 FA | `511b7a360` | re-port onto upstream's typed loader; **native BF16 math carried** (D1a) |

| item | value |
|---|---|
| build | `cd ~/llama.cpp && ~/bin/build-llama-rocm` (`build-rocm`, ROCm 10.2.0, gfx1201, VMM **on**) |
| per-rung binaries | `~/llama.cpp/build-rocm/bin-r03`, `bin-r04` (+ `bin-r381`, `bin-r382` shipping references) |
| coherence reference | **`100 chars sha=1c5d32ac537d`** (`Qwen3.5-4B-Q8_0`, 1 GPU, `-sm layer`, `--seed 42 --temp 0 -n 20`) |
| FA instance set in the CMake cache | `q4_0-q4_0;q4_1-q4_1;q5_0-q5_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;f8_e4m3-f8_e4m3` — **no `iq4_nl` yet** (block 05 legalises it) |
| delivery repo | clean; campaign record committed (latest `38a9362b`) |

**A pristine `db1165480` GPU build hangs** (the r328 campaign's base blocker — VMM `#30542` address-reserve
before `cuMemCreate`).  Block 00's revert is what makes every rung run.  A pristine baseline is only usable as
`-DGGML_HIP_NO_VMM=ON` (separate build dir).  Do **not** use the pristine worktree `~/llama-pristine-r383`'s
current `build-rocm` as a GPU baseline (it hangs), and **do not touch `~/llama-scratch`** (it holds an
unrelated WIP campaign at `3a4a96b61` with 23 uncommitted files).

---

## §2 What the rungs did (the parts a fresh session needs)

- **R00** resolved 5 files: `ggml-backend-meta.cpp` (keep the delivery's cold-helper/alias-chain dispatcher;
  adopt upstream `dc8e7ebf5`'s `SPLIT_AXIS_UNKNOWN` at the three "not in a meta buffer" sites — **D6**),
  `llama-memory-recurrent.cpp` (union `rs_replay`), `llama-quant.cpp` (take upstream's `tname`), `kimi-linear.cpp`
  (upstream's `build_lora_mm` + our `d_inner_qkv` rename), `tests/test-alloc.cpp` (union both tests).
- **R03** is the semantic collision: upstream `d35dc4d9e` replaced GDN rollback with **replay**; R03 keeps
  **both** (upstream's `rs_replay` dispatch first, then the delivery's `keep = n_rs_seq > 0` snapshot path), and
  moves the delivery's `n_rs_batch` from **op param 1 to op param 3** (upstream uses 1 = `n_pend`, 2 = `keep`).
  The chunked GDN kernel is unchanged and runs in both modes.  **D4 is open at the final A/B** (see §4).
- **R04** is the FA re-port: upstream `94a1e4b72` built a K/V-typed loader but instantiates only F16/F16 and its
  tile launcher hardcodes `need_f16_K/V = true`.  R04 adds `ggml_cuda_fattn_kv_dtype<BF16>` and **three**
  `flash_attn_load_tile_impl` specialisations (`bf16->bf16` native, `bf16->half2` fallback, `bf16->float`
  compile-only), a `bf16-bf16` tile instance (12 generated files + header externs), the type-derived
  `need_f16`, and a BF16 destination arm in upstream's new fused `rms_norm_mul_rope`.  The rope→SET_ROWS guard
  moved to `fusion.cu` and is dropped there.
  **The native BF16 math is a correctness requirement** (8-bit exponent vs F16's 5): with
  `T_vec_dot = nv_bfloat162`, the KQ and PV phases keep BF16 registers and use `v_dot2_f32_bf16`; the
  `ggml_cuda_mad(nv_bfloat162)` / `ggml_cuda_bf16_perm_*` helpers are live again.  Measured cost: none
  (BF16 7573.3/92.60 vs F16 7581.5/92.50 t/s at pp2048/tg128).

---

## §3 Decision register (read `DECISIONS.md` for the full entries)

| id | status | what |
|---|---|---|
| D1 / D1a | **DONE (R04)** | re-port FA onto upstream's typed loader; **native BF16 math carried** (correctness) |
| D4 | **DECIDED (rule), OPEN at the final A/B** | GDN replay vs snapshot. Now: **keep the union.** At R18: **snapshot wins → keep the union and make snapshot the default; replay wins → drop the snapshot with zero tombstones.** Record in `RUNGS.md` §R18 + `WORKLOG.md`; the default flip is part of the same change |
| D5 | merged at R03 | recurrent states in place (`in_place`/`from_cache`); our `s_copy_extra` gather kept |
| D6 | recorded at R00 | `dc8e7ebf5` TP single-device semantics; **re-examine `0300` against it at R18** |
| D2 | **open, at R08/R10** | `b671865c7` moved the fusion code to `fusion.cu`; follow upstream's layout (relocate, no feature change) |
| D3 | **open, at R11** | upstream's FA **indexed bias** / hy_v4 DSA vs the delivery's QSA/indexer; re-affirm or re-decide before keeping |
| D7 | open, R09/R15 | `moe-cache` cross-backend experts / host-weight copy |
| D8 | open, R06/R07 | HIP few-row MMQ WMMA (RDNA3.5) vs block 06/07's paths |
| D9 | open, R08/R12 | upstream top-k MoE weight-norm + sum-bias fusion vs ours |
| D10 | open, R08 | upstream RMS_NORM+MUL+MROPE fusion vs the delivery's narrow-norm fusion |

**Rule:** stop and ask the maintainer before deleting delivery code, adding/renumbering a block, or changing
the default of a delivery feature.  Gate-green is not approval.

---

## §4 The final-rung obligations (R18) — do not start these before the climb ends

1. **D4 A/B** on the delivery's own MTP/rollback shapes (replay vs snapshot) + the chunked-prefill arms; apply
   the D4 rule above.
2. **`0300` / D6**: decide whether upstream's single-device TP fix makes `-sm relaxed-tensor` unnecessary; it is
   the temporary block and is not counted in `v<N>`.
3. Re-cut the blocks from the ladder (squash rung repairs into their owning blocks), regenerate
   `patches/` (**do not hand-edit**), `release.json`, `rdna-boosts-all.patch`
   (`scripts/make-patches.sh` then `scripts/make-release.sh` from a canonical fork at `db1165480`; the `.tip` is
   what `scripts/fork-refresh.sh` prints).
4. **File-set reconciliation** per rung *and* on the whole set:
   `scripts/check-rung-file-sets.py --rung NNNN --new-chain ~/llama.cpp --new-base db1165480` and a whole-set
   pass; a deliberate retirement goes in `patches/FILE-SET-RETIREMENTS.tsv`.
5. **Re-cut `optional/0100` and `optional/0101`** against the new default tree, then
   `scripts/gate-optional-build.sh` (gate 47) — check 8 only proves they apply.
6. **Regenerate the three generated docs** (`tools/{cli,completion,server}/README.md`) via
   `scripts/check-gen-docs.sh`; block 16 owns the fold.
7. Full gate ladder per `MANIFESTS.md` (prefill-logit KLD, host-pool, kv-residency, fused-probe, moe-promise,
   MTP four-axis, `check-shlib-symbols` on both VMM and NO_VMM, `validate-set.sh`, `check-offline-tests.sh`,
   …), then the fork refresh (`scripts/fork-refresh.sh --build --gates --push`) and the off-host container
   build + `--verify-only`.
8. `WORKLOG.md` entry (top), `INVARIANTS.md` amendments, `patches/README.md` block notes, `CAMPAIGNS.md`
   (move this campaign to `archive/work/`), and a **zero-tombstone** cleanup of anything the climb orphaned.

---

## §5 R05 — the next rung (block 05, `015b1fb31`)

**What it is:** the FA **band** (RDNA band/WMMA kernel selection), **native quantized K/V** in the tile kernel
(q8_0/q4_0/q4_1/q5_0/q5_1, and `iq4_nl`), the **derived kq mask** (a compact mask form), and the **padded GQA-6
tile fold** (r376, contributor PR #362; a dedicated kernel copy, `GGML_HIP_FA_TILE_GQA6_FOLD`, gate 50).  The
block also touches `llama-cparams.h`, `llama-graph.{h,cpp}`, `llama-context.cpp`, `ggml/include/ggml.h`,
`ggml/src/ggml-cpu/ops.cpp`, `ggml/cmake/common.cmake`, and `tests/test-backend-ops.cpp`.

**Expected conflict map** (from `probe-conflicts.py`, run at R03 — *pessimistic*, chained): 13 paths —
`ggml/cmake/common.cmake`, `ggml/include/ggml.h`, `ggml/src/ggml-cpu/ops.cpp`,
`ggml/src/ggml-cuda/fattn-common.cuh`, `fattn-mma-f16.cuh`, `fattn-tile.cuh`, `fattn-vec.cuh`, `fattn.cu`,
`template-instances/generate_cu_files.py`, `src/llama-context.cpp`, `src/llama-cparams.h`,
`src/llama-graph.cpp`, `src/llama-graph.h`; plus rename/delete conflicts in the mma template instances.  The real
set will differ (R04 already changed the tile kernel).  Re-run the probe only if useful:
`python3 wip/upstream-rebase-261129/probe-conflicts.py ~/llama.cpp` (it writes `conflict-map.json`).

**Method — same as R04: take upstream's FA files wholesale, then re-express.**
1. `git cherry-pick 015b1fb31`.  For `fattn-tile.cuh` / `fattn-tile.cu` / `fattn-common.cuh` /
   `fattn.cu` / `fattn-mma-f16.cuh` / `fattn-vec.cuh`, resolve by taking **upstream's** file and porting the
   delivery's additions onto it — do not merge the pre-refactor kernel text.
2. **Quantized K/V as type combos:** add `ggml_cuda_fattn_kv_dtype` arms for the quantized types and
   `flash_attn_load_tile_impl` specialisations that dequantise a block into `half2`/`float` (the vec path's
   `dequantize_V_*` / `vec_dot_fattn_vec_KQ_*` helpers in `fattn-common.cuh` are the reference maths; the
   delivery's block-05 tile loaders are the reference implementation).  Add the same-type pairs
   (`q8_0-q8_0`, `q4_0-q4_0`, …) to `TYPES_KV_TILE_PAIRS` in `generate_cu_files.py`, add the types to
   `FA_TYPES` in `ggml/cmake/common.cmake`, and add the header extern rows.  `iq4_nl` is the delivery's
   `--kv iq4_nl` pair; the release build's `GGML_CUDA_FA_QUANTS` must include `iq4_nl-iq4_nl` again once the
   instance exists (the cache currently lacks it; you may need
   `EXTRA_CMAKE_FLAGS='-DGGML_CUDA_FA_QUANTS=...;iq4_nl-iq4_nl'` for the first build, then the cache keeps it).
3. **Non-FA parts of block 05:** re-port the band predicates, the derived-kq-mask ABI (`src[6..8]` as upstream's
   kv_rows took `src[5]`), the `llama-cparams`/graph/context plumbing, and the CPU `ops.cpp` side against
   upstream's current `llm_attn_mask` (`raw`/`rows`) and rotation-constants handling.
4. **GQA-6 fold (r376):** it is a *kernel copy* of the tile kernel; re-sync it to the new typed kernel (or
   re-express it as the padded-GQA-6 instance/dispatch).  Gate 50 (`scripts/gate-gqa6-fold.sh`) must fire by
   default on RDNA3_0 and be refused (no census) on RDNA4.
5. **Validate:** build; coherence at F16, BF16 and the quantized KV (`-ctk q8_0 -ctv q8_0`, `-ctk iq4_nl`);
   `test-backend-ops -o FLASH_ATTN_EXT` (filter with `-p` if the full matrix is too long); the prefill-logit
   gate (`scripts/gate-prefill-logits.sh`, block 05 is a prefill kernel change); `gate-gqa6-fold.sh`; and an
   A/B against `bin-r04` for the band/fold.  Snapshot `bin-r05`.

**R05 starts with:**
```bash
cd ~/llama.cpp && git status --short && git log --oneline -1     # expect 511b7a360
git cherry-pick 015b1fb31
```

---

## §6 Remaining ladder (R06–R18), from the probe

| rung | block | commit | conflicts (pessimistic) | notes |
|---|---|---|---|---|
| R06 | 06 MMB | `e36c79674` | 1 (`ggml-cuda.cu`) | D8 (HIP few-row MMQ) |
| R07 | 07 k-quant / mmvq | `255178d60` | 3 (`ggml-cuda.cu`, `mmvf.cu`, `mmvq.cu`) | D8 |
| R08 | 08 fusions | `388c0b282` | 8 (`ggml-cuda.cu`, `mmq.cu`, `mmvq.cu`, `norm.cu/.cuh`, `quantize.cu/.cuh`, `topk-moe.cu`) | **D2/D9/D10**; the fusion dispatcher is block 10's |
| R09 | 09 host-resident MoE | `e66f6c5fd` | 11 | **D7** |
| R10 | 10 slab/fusion/async ring | `a83d0b580` | 12 | **D2** (fusion.cu move) |
| R11 | 11 qwen4exp | `3d0e343ec` | 8 | **D3** (indexed bias) |
| R12 | 12 campaign remainder | `c235b3b22` | 6 | D9 |
| R13 | 13 MTP draft vocab | `d8f1008af` | 3 (`qwen35*`, `qwen4exp.cpp`) | — |
| R14 | 14 streamed KV | `6a16fbbe1` | 3 | D4 |
| R15 | 15 UMA GTT store | `03b79645e` | 0 | D7 |
| R16 | 16 server admission | `85881b01b` | 1 (`server-context.cpp`) | — |
| R17 | 17 TQ1_0/TQ2_0 | `b9a3c9b6e` | 1 (`ggml-cuda.cu`) | gate 42 |
| R18 | 0300 relaxed-tensor | `a3ca9de0a` | 1 (`ggml-backend-meta.cpp`) | **D6**; temporary block |

(Conflicts are the chained probe's counts; each rung re-measures.)

---

## §7 Traps that bit this campaign (do not repeat)

1. **Auto-merged hunks can be semantically wrong.**  R03's `gated_delta_net.cu` read op param 1 as *both*
   `n_rs_batch` and `n_pend`; R04's tile launcher silently passed `need_f16=true` for a BF16 instance.  Read
   every auto-merged hunk in a file both sides touched, not just the `<<<<<<<` regions.
2. **GPU faults write `gpucore.*.gpu` into the cwd** (170 MB).  `git add -A` will commit it.  Always
   `git status --short` and check for untracked large files before committing; `rm` them.
3. **`git checkout --ours` during a cherry-pick updates the worktree but not the index** — `git add` the file
   (or it stays `UU`).
4. **`generate_cu_files.py` is manual and its output is committed.**  Run it from
   `ggml/src/ggml-cuda/template-instances/`; only the intended new files should appear (`git status`).  Its
   `TYPES_KV_*` lists control which instances exist; a type referenced by a dispatch but not generated is a
   link error, and the CMake cache's `GGML_CUDA_FA_QUANTS` must include the combo.
5. **The `--version` commit stamp is the HEAD at configure time.**  If you build while a cherry-pick is still
   in progress (before `cherry-pick --continue`), the binary's stamp is the previous commit.  Rebuild after the
   commit (warm, seconds) before snapshotting a `bin-rNN`.
6. **The pristine base hangs** (VMM blocker) — see §1.  Never use it as a GPU baseline unless built
   `-DGGML_HIP_NO_VMM=ON`.
7. **Timeouts:** keep GPU commands inside `timeout 300` unless a build genuinely needs longer; never run
   benchmarks in parallel; pin `HIP_VISIBLE_DEVICES` on every multi-device arm.
8. **The delivery repo's `wip/` is tracked** — commit the campaign record there as you go; never commit
   delivery artifacts (`patches/`, `release.json`) during the climb.

---

## §8 Measurement / A-B protocol

- Rung performance reference is **the previous rung's `bin-rNN`** (same config, same base), not `bin-r382`
  (247 commits behind) and not a pristine build (it hangs).  Record pp/tg at a fixed shape, `-r 3`.
- Text is the first oracle: same-seed greedy at 1 GPU `-sm layer`, hash with
  `scripts/extract-generated.py` (from the delivery repo; the model is
  `/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf`).  Text equality is necessary, never sufficient — a
  uniform prefill shift and (as D1a showed) a dynamic-range change can both hide behind it.
- Op matrices used so far: `test-backend-ops -o GATED_DELTA_NET`, `-o ROPE`,
  `-o FLASH_ATTN_EXT -p 'type_K=bf16,type_V=bf16'`.  For R05 add the quantized KV pairs and the full
  `FLASH_ATTN_EXT` matrix (or filtered) — it is the FA oracle.
- **OWED (R04):** a large-magnitude BF16 FA arm (K/V and logits beyond F16's 65504) that actually exercises the
  dynamic-range property; the ordinary op matrix cannot see it.  Add it with the FA gate revision.

---

## §9 First actions for the new session

1. Read this file, `COLD-START.md`, `RUNGS.md` (the last three rungs), `DECISIONS.md` (D1a, D4).
2. Verify §1 (clean `rebase-r383` at `511b7a360`).
3. Start R05 per §5.  At the first genuine decision point (or a conflict that would delete delivery code),
   **stop and ask**; record the answer in `DECISIONS.md` and the rung in `RUNGS.md`.
4. Keep `bin-rNN` snapshots, update `RUNGS.md`'s ledger and section, and commit the campaign record in the
   delivery repo after each rung.
