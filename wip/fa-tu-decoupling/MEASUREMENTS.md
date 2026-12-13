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
