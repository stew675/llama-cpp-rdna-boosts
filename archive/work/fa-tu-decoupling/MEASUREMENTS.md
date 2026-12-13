# MEASUREMENTS — what was measured, with what, and what is still owed

Every number below was taken on 2026-12-12 on the maintainer's box (`16` cores) against the `~/llama.cpp`
checkout of the **r502 default tree**, build dir `build-rocm`, generator `Unix Makefiles`, configured
`-DGGML_CUDA_DEVICE_ARCHES="gfx1150"`, ccache **bypassed** for the per-TU timings (the recorded command
line has no launcher, so the replay is a cold compile).

**Caveats, stated once and binding on anyone quoting these:** the canonical build here is `gfx1201`; compile
cost differs a few percent per arch, so the *ratios* and the *object counts* are the transferable results and
the absolute seconds are not. Two numbers below are **derived**, not measured, and are labelled `(derived)`.
Nothing here is end-to-end measured for a *whole* rebuild after a policy edit — that is `S0`'s job.

---

## M1. Rebuild blast radius (the campaign's core claim)

Method — [`tools/rebuild-matrix.sh`](tools/rebuild-matrix.sh), which per header: saves the mtime, touches the
file, asks the build system what it *would* do (`cmake --build <dir> --target ggml-hip -- -n`), counts the
unique `-o …<name>.o` targets, and restores the mtime under a `trap`.

| header touched | objects rebuilt | of which `template-instances/fattn-*` | delivery-added lines / hunks |
|---|---:|---:|---|
| `ggml-cuda/common.cuh` | **315** | 171 | 1937 / 107 |
| `ggml-cuda/vecdotq.cuh` | 207 | 171 | 637 / 32 |
| `ggml-cuda/fattn-common.cuh` | 178 | 171 | 1831 / 119 |
| `ggml-cuda/fattn-rdna.cuh` | 178 | 171 | 700 / 17 (file created by block `0000`) |
| `ggml-cuda/fattn.cuh` | 178 | 171 | 19 / 2 (of 26 lines) |
| `ggml-cuda/fattn-mma-f16.cuh` | 158 | 157 | 1505 / 128 |
| `ggml-cuda/fattn-tile.cuh` | 9 | 8 | 999 / 99 |
| `ggml-cuda/mmq.cuh` | 29 | 0 | — |
| `ggml-cuda/fattn.cu` (dispatcher) | **1** | 0 | — |
| `ggml-cuda/ggml-cuda.cu` | 1 | 0 | — |

Interpretation: the backend has 315 objects in total, so `common.cuh` is a whole-backend rebuild; and 171 of the 209 objects under
`template-instances/` share one include cone (plus 7 family/auxiliary TUs = 178 in total) whose top is the delivery's own policy
layer.

## M2. Per-TU cost (single-threaded, ccache bypassed)

Method — [`tools/tu-cost.sh`](tools/tu-cost.sh): take the exact command from
`build-rocm/compile_commands.json`, redirect its `-o` to a scratch path, run it, report wall / peak RSS.

| TU | wall | peak RSS | object |
|---|---:|---:|---:|
| `fattn-tile-instance-q8_0-q8_0.cu` (1 pair × 12 head sizes) | **120.6 s** | 773 MB | 17.8 MB |
| `fattn-mma-f16-instance-q8_0-q8_0-ncols1_8-ncols2_4.cu` | 64.7 s | 389 MB | 4.0 MB |
| `fattn-mma-f16-instance-f16-f16-ncols1_1-ncols2_16.cu` | 14.0 s | 225 MB | 0.9 MB |
| `fattn-mma-f16-band-q8_0-q8_0-fetch-ahead-ncols1_8-ncols2_8-dkq256-dv256.cu` | 5.3 s | 220 MB | 0.3 MB |

`(derived)` one policy-header edit invalidates those 178 objects (171 instance TUs); at the measured per-TU range (5-120 s,
tile-heavy) that is roughly 5-6 thousand CPU-seconds, i.e. **~6-8 min of wall at `-j16`** — the number a
developer feels. It is derived from the two tables above and must be confirmed as a single measured rebuild
in `S0`.

## M3. Population and provenance counts

```bash
# objects per family, in the build dir
cd ~/llama.cpp/build-rocm/ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/__/ggml-cuda/template-instances
ls fattn-tile-instance*.cu.o | wc -l   # 6   (diagonal pairs)
ls fattn-vec-instance*.cu.o  | wc -l   # 7
ls fattn-mma*.cu.o           | wc -l   # 157 (incl. band / wide / fetch-ahead slices)
ls *.cu.o                    | wc -l   # 209 (the rest are MMQ/MMVQ/dequant instances)
find ~/llama.cpp/build-rocm/ggml/src/ggml-hip -name '*.o' | wc -l   # 315
```

Delivery share of each header, across the 20 default blocks:

```bash
cd ~/llama-cpp-rdna-boosts
awk -v f="b/ggml/src/ggml-cuda/fattn-rdna.cuh" \
  'BEGIN{inf=0;a=0;h=0} /^diff --git /{inf=($4==f)} inf&&/^\+\+\+/{next} inf&&/^\+/{a++} inf&&/^@@/{h++} END{print a, h}' \
  patches/*.patch
# fattn-rdna.cuh 700 17 · fattn-common.cuh 1831 119 · common.cuh 1937 107 · fattn-tile.cuh 999 99
```

## M4. The dev-loop workaround (documented, not a fix)

For a *policy* iteration where the feature under test is not KV-type-specific, the sanctioned fast loop is a
reduced instance set plus ccache:

```bash
EXTRA_CMAKE_FLAGS='-DGGML_CUDA_FA_QUANTS=f16-f16' BUILD_DIR=build-rocm-f16 ~/bin/build-llama-rocm
```

That builds 1 pair instead of 7 and is fine for header/dispatch work. **It is not a measurement build**: a
gate or a benchmark must use the shipped default list, or the numbers are not the product (the
`AGENTS.md` default-on rule, same reasoning). The campaign's aim is to make this workaround unnecessary,
not to recommend it.

## M5. Upstream-base facts that make the campaign's premise checkable

At the delivery's base (`8e821c729`), upstream compiles the **tile and MMA** families for exactly one pair:

```bash
cd ~/llama.cpp
git show 8e821c729:ggml/src/ggml-cuda/template-instances/generate_cu_files.py | sed -n '10,15p;74,100p'
#   TYPES_KV          = [F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, BF16, F8_E4M3]
#   TYPES_KV_TILE_MMA = ["GGML_TYPE_F16"]        <- tile: 1 pair, mma: 1 pair
#   loop 1: TILE  over TYPES_KV_TILE_MMA x TYPES_KV_TILE_MMA x 12 head sizes
#   loop 2: VEC   over TYPES_KV x TYPES_KV
#   loop 3: MMA   over TYPES_KV_TILE_MMA x TYPES_KV_TILE_MMA x (ncols1, ncols2)
git show 8e821c729:ggml/CMakeLists.txt | grep 'FA_QUANTS "'   # 5 pairs, all diagonal
```

So "vanilla llama.cpp does not have this problem" is literally true for the two expensive families: it keeps
them at `f16-f16` and converts the cache at run time. The delivery's native typed read is what creates the
pair × shape instance set — and it is also what the delivery exists to sell. The campaign does not question
that trade; it removes the *coupling* that lets a policy edit invalidate it.

## M6. What `S0` owes, and what would refute the design

Owed before any step is called done:

1. The matrix above **re-run** on the current release tree (numbers drift with every block that touches the
   cone) and on `gfx1201`, recorded as the baseline.
2. One **measured** end-to-end rebuild after touching `fattn-rdna.cuh` with ccache on (the misses are the
   cost) and off — the `(derived)` figures in M2 replaced by real ones.
3. A per-family re-measure at `S3` (tile) and `S4` (MMA): objects rebuilt for a policy edit, and cold-build
   wall for `--target ggml-hip`, before/after.

What would refute the campaign, recorded rather than argued away:

* `S1`'s neutral-move proof fails (a differing token stream) and the cause is that a policy predicate is
  evaluated *inside* a kernel body (then the predicate is a kernel-shape input, not policy, and the split
  has to be drawn somewhere else).
* `S3`'s table dispatch cannot reproduce a per-instantiation launch bound or dynamic shared-memory size
  (today those are `constexpr` per instance; the fallback is to keep the case templated and stop at `S2`).
* `S2`'s call-site census shows "most TUs call the delivery's `common.cuh` additions", making the narrowing
  a wash — then `S2` is dropped and recorded as such.

---

# M7. `S1` as built: the policy TU split (measured 2026-12-13, r507 tree, gfx1201)

Everything in this section was measured on the **r507 release tree** (`8ab18c02b`), build `build-rocm`
(`Unix Makefiles`, `gfx1201`, the 7-pair `GGML_CUDA_FA_QUANTS` default, 32 cores), by the box's own
`make -n` and by real builds.  The prototype is
[`prototype/S1-policy-tu-split.patch`](prototype/S1-policy-tu-split.patch).

## M7.1 The design's `S1` shape does not reach its own oracle — the bodies must leave the cone

`S1` as [`DESIGN.md`](DESIGN.md) §F4 wrote it ("split `fattn-rdna.cuh` into a constexpr half plus
`fattn-rdna-policy.cuh`, and add four `#include`s to the four TUs that call the policy layer") **cannot**
produce `178 -> ~4`.  The reason is the measurement in §F2 read one level deeper than the design did:

* `_tile_case<>` / the MMA case are **templates defined in `fattn-tile.cuh` / `fattn-mma-f16.cuh`**, and each
  instance TU *explicitly instantiates* them (`DECL_FATTN_TILE_CASE`).  So the launcher half is not "in
  `fattn-tile.cu`"; it is inside every instance TU's cone, and it is the half that calls the policy.
* A header of **inline bodies** is therefore still in that cone whatever file it lives in.  Splitting
  `fattn-rdna.cuh` into two headers buys exactly nothing while `fattn-tile.cuh` includes the policy one.

The shape that does reach the oracle is one step further: the policy becomes an **API (declarations) plus one
translation unit**.  Instance TUs then see declarations, which do not change when a body changes.

## M7.2 The split, as built

| file | owner | content |
|---|---|---|
| `ggml-cuda/fattn-rdna.cuh` | delivery (block `0000`) | **kernel shape only**: `GGML_CUDA_FA_Q8_CHUNK`, `enum fattn_kv_native_type`, `FATTN_KV_NATIVE_PER_OPERAND`, `ggml_cuda_fattn_native_type_from_kernel<>` (a `constexpr` the kernels read in `if constexpr`), plus `#include "fattn-rdna-policy.cuh"`.  685 -> 69 lines. |
| `ggml-cuda/fattn-rdna-policy.cuh` | delivery (**new**) | 10 declarations.  37 lines. |
| `ggml-cuda/fattn-rdna-policy.cu` | delivery (**new**) | the bodies, moved **verbatim**; the 10 exported ones lose `static inline`, the rest stay `static inline` inside the TU.  638 lines. |

Two things fell out of the split rather than being designed in:

* `fattn-rdna.cuh`'s "**Include-order requirement**: must be included AFTER `FATTN_KQ_STRIDE` is defined" note
  is gone — `FATTN_KQ_STRIDE` is used only by `ggml_cuda_fattn_band_wmma_applies`'s body, so the header no
  longer depends on its includer's macro order at all.  The constraint (and `ggml_cuda_flash_attn_ext_has_mask`)
  moved to `fattn-rdna-policy.cu`, which includes `fattn-common.cuh`.
* **Zero upstream seams.**  `SEAMS.tsv` predicted four `include` rows; the include lands in
  `fattn-rdna.cuh`, which the delivery owns, so the row set stays **empty**.  The split touches no file
  upstream owns and adds no `signature`/`removal` row.

## M7.3 Rebuild matrix, before and after

`tools/rebuild-matrix.sh` on the same build dir; `objects` is the dry-run count for `--target ggml-hip`.

| header touched | before | after |
|---|---:|---:|
| `fattn-rdna-policy.cu` (a policy **body**) | — (did not exist) | **1** |
| `fattn-rdna-policy.cuh` (the **API**) | — | 179 (171 instance TUs) |
| `fattn-rdna.cuh` (kernel shape) | 178 (171) | 179 (171) |
| `fattn-common.cuh` (upstream launcher) | 178 (171) | 179 (171) |
| `common.cuh` | 317 (171) | 318 (171) |
| `fattn.cu` (the dispatcher) | 1 | 1 |

(The `+1` everywhere is the new TU itself.)  A **body** edit is the archetypal edit — tuning a band
threshold, adding an arm to a predicate, adjusting a native-read condition — and it went from 178 objects to
**one**.

## M7.4 Wall clock: the number the complaint is about

Method: `cmake --build build-rocm --target ggml-hip -j 24`, ccache **on** (the real dev loop), with a real
content edit in both arms — the same edit, one integer: `GGML_HIP_FA_BAND_H256_MIN_WORK`'s default
`20000 -> 20001`.

| arm | objects compiled | wall | CPU |
|---|---:|---:|---:|
| **before** (`fattn-rdna.cuh`) | 178 | **4 m 54 s** | 111 m 34 s |
| **after** (`fattn-rdna-policy.cu`) | 1 | **1.3 s** | 1.1 s |

And the control that explains why ccache is not the answer: a **`touch` with unchanged content** on
`fattn-rdna.cuh` rebuilds the same 178 objects in **1.6 s** (all hits).  ccache already saves you from a
`touch`; it cannot save you from an *edit*, because the preprocessed stream really did change.  That is the
whole defect, and the split removes it.

Per-TU cost of the new TU, ccache bypassed (`tools/tu-cost.sh`): **wall 0.95 s, peak RSS 171 MB, object
14 KB** — i.e. the one object a policy edit now pays for.

Cold-build cost: **unchanged** (the transition build measured 111 m 37 s of CPU, against 111 m 34 s before).
The policy bodies are a negligible fraction of a 120 s tile TU, exactly as §F3's "cold build unchanged"
predicted; the win is in what an *edit* invalidates, not in the total.

## M7.5 Correctness evidence (a code move, not a code change)

1. **Line-set equality.** Of the 583 non-blank lines removed from `fattn-rdna.cuh`, **578 appear verbatim**
   in the new files (modulo the `static inline` prefix the 10 exported definitions lose).  The 5 that do not
   are two comments the move made wrong: the obsolete `FATTN_KQ_STRIDE` include-order note, and "the
   predicates below" (reworded to name `fattn-rdna-policy.cu`).  **No logic line was edited.**
2. **Same-seed greedy text**, Qwen3.8-27B Q4_K_XL, 1 GPU, `-ctk q8_0 -ctv q8_0`, `-n 32`:
   `139 chars sha=ad1333a99867` — identical before and after.
3. **Dispatch census**, `GGML_CUDA_FA_STAGE_PROBE=1 -lv 4` (the existing `fa-probe dispatch` line, which
   prints the chosen family and `natK`/`natV` from `ggml_cuda_fattn_kv_native_type` — i.e. straight through
   the new extern call): **byte-identical**, on both the default arm (32 `MMA_F16` + 80 `TILE`, `natK=1
   natV=1`) and the band-forced arm (`GGML_HIP_FA_BAND_WMMA_H256=1`: 112 `MMA_F16`, same `nat`s).  So the
   policy really ran, and it took the same decisions.
4. `test-backend-ops -o FLASH_ATTN_EXT`: **7763/7763** passed.
5. `scripts/check-shlib-symbols.sh`: all 16 shipped libraries resolve every symbol (the new TU boundaries are
   the class this checks).

## M7.6 Status: `S1` is FOLDED as r508

The split ships in `patches/` (tree `cc17c612cd0546db8442a0dd13f7b5fc5978d5dc`, tip `23bf92d99`) and the
optional `0101` was re-cut against it in the same change.  Re-verified on the **shipped** tree, not the
prototype: a policy body edit rebuilds **2 objects in 2.6 s** (`llama-cli`, so the `.so` link is included --
`ggml-hip` alone is 1 object / 1.3 s); `test-backend-ops -o FLASH_ATTN_EXT` **7763/7763**; same-seed greedy text
`sha=ad1333a99867`; `check-shlib-symbols.sh` green; `validate-set.sh` and gate 38 green (the 4 re-cut deltas are
`moved, not retired` decision rows in `patches/FILE-SET-RETIREMENTS.tsv`); `gate-optional-build.sh` (47) PASS on
the optional tree `fbe320b2`; `gate-mixed-kv.sh` **12/12** there.  The block re-cut is reproducible:
`tools/split-policy.py --self-test` and `tools/recut-s1.py --proto …` (both in `tools/`).

What is still owed on `S1`

* The **optional block `0101` re-cut** — it is affected, and [one exists](prototype/0101-mixed-kv-onsplit.patch).
  See [`OPTIONAL-INTERACTION.md`](OPTIONAL-INTERACTION.md).
* `gate-prefill-logits.sh` (a release owes it for a prefill-kernel change; nothing here changes arithmetic,
  so it is a confirmation rather than a risk) and `gate-spec-purity.sh` (`plain == draft-mtp`) if the split
  ships as a delivery change.

---

# M8. `S2`'s call-site census (`common.cuh`) — the measurement §F4 asks for *before* any move

`S2` says: *first measure how many TUs actually call the delivery's `common.cuh` additions; if the answer is
"most of them", the step is dropped.*  Measured over `patches/` (the 20 default blocks) and the tree:

* the delivery adds **52** `static inline` functions to `common.cuh` (plus the struct fields, which are out
  of scope by §F4's own reasoning);
* those 52 functions account for **98 (function, file) call edges** — 52 functions, 98 call sites;
* the largest single fan-out is **8 files** (`ggml_cuda_mad`), then 7, 7, 6, 5, 5, … and a long tail of 1-2;
* the widest *cone* contributors among them are the two used from a kernel header every instance TU includes
  (`ggml_cuda_bf16_perm_ll` / `_hh`, from `fattn-tile.cuh`) and `ggml_cuda_grid_stall_pad` (from
  `fattn-common.cuh`), i.e. exactly the ones that cannot be narrowed.

**SHIPPED (r509), and the measurement beat the estimate.**  The seam chosen from this census is the 14
functions with a cone of 1-13 objects (11 host → `gmml-cuda/common-rdna-host.cuh`, 3 device →
`common-rdna-dev.cuh`); the three `common.cuh` calls and the four wide helpers stay.  Measured on the shipped
tree: a one-line edit in a moved function rebuilds **14 objects in 1 m 32 s** (318 objects before, i.e. the whole
backend), and `common-rdna-dev.cuh` is 10.  The tree is behaviour-neutral (greedy text `sha=ad1333a99867`,
`git diff` against r508 = 17 include lines + 219 moved lines).  Reproduce with
`tools/split-common.py --self-test` + `tools/recut-s2.py`.

The pre-move verdict, kept because it is what decided to do the step at all: **`S2` is viable but modest, and it
is not a wash.**  Moving the free functions to a delivery header
makes an edit to one of them rebuild only its caller files' TUs (1-8 objects each) instead of 315 — that is
the "315 -> tens" the design predicted — but no single function carries more than 8 callers, so the win is
per-function and the work is ~52 moves plus include lines at ~30 call sites.  `S2` stays where the ladder
puts it: after `S1`, and only if the maintainer wants the `common.cuh` half as well.
