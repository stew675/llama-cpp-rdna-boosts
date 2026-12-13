# DESIGN — separate the FA *policy* layer from the kernel instantiations

Campaign: [`README.md`](README.md).  Re-base constraint: [`REBASE.md`](REBASE.md).  Numbers and commands:
[`MEASUREMENTS.md`](MEASUREMENTS.md).  This file is the design; it contains no source change.

---

## F1. The include cone, as it stands

The instance TUs are generated one per `(type_K, type_V)` pair (tile, vec) or per pair × `(ncols1,
ncols2)` slice (mma), and each one is a small file that includes a kernel header:

```
fattn-tile-instance-<K>-<V>.cu      → fattn-tile.cuh      → common.cuh
fattn-vec-instance-<K>-<V>.cu       → fattn-vec.cuh       → fattn-common.cuh (3436 lines)
fattn-mma-f16-instance-<K>-<V>-…cu  → fattn-mma-f16.cuh   →     ├─ line 286: #include "fattn-rdna.cuh" (684)
                                                             └─ fattn.cuh (26 lines)
```

`fattn-common.cuh` is upstream's, but it carries **1831 delivery-added lines across 119 hunks**; it owns
`launch_fattn<>`, the staging/F16-scratch rules and the alloc-side predicates. `fattn-rdna.cuh` is
**entirely** delivery code (created by block `0000`, +700 lines across 17 hunks in five blocks) and
`fattn.cuh` is 19/26 delivery.

Measured blast radius (dry-run object count after `touch`, `tools/rebuild-matrix.sh`):

| header | objects | FA instance TUs |
|---|---:|---:|
| `common.cuh` | 315 | 171 |
| `vecdotq.cuh` | 207 | 171 |
| `fattn-common.cuh` | 178 | 171 |
| `fattn-rdna.cuh` | 178 | 171 |
| `fattn.cuh` | 178 | 171 |
| `fattn-mma-f16.cuh` | 158 | 157 |
| `fattn-tile.cuh` | 9 | 8 |
| `fattn.cu` | 1 | 0 |

The instance population is 209 `.cu.o` in `template-instances/` (6 tile pairs, 7 vec pairs, 157
mma/band/wide/fetch-ahead slices), so **171 of them are in the same cone**: a policy edit
invalidates those 171 plus 7 family/auxiliary TUs (178 objects) while the dispatcher file (`fattn.cu`, the file most edits actually touch) invalidates one.

## F2. Why the cone is that wide — the instance TU instantiates a LAUNCHER

```
#define DECL_FATTN_TILE_CASE(DKQ, DV, type_K, type_V)          \
    template void ggml_cuda_flash_attn_ext_tile_case           \
    <DKQ, DV, type_K, type_V>(ggml_backend_cuda_context &, ggml_tensor *)
```

`_tile_case` is not the kernel: it is the function that computes the launch config and calls
`launch_fattn` (32 references to `launch_fattn` inside `fattn-tile.cuh`). The MMA case is the same shape.
So each per-pair TU compiles:

* the kernel template for its pair and shape, and
* **a full copy of the launcher machinery** for its shape — which is what pulls `fattn-common.cuh`, and
  through it the delivery's policy headers, into all 171 instantiations.

`launch_fattn` already takes the kernel as a **function pointer**:

```cpp
using fattn_kernel_t = void (*)(...);                                    // fattn-common.cuh:141
void launch_fattn<DV, ncols1, ncols2, T_K_stride, T_V_stride, force_split>(
    ggml_backend_cuda_context & ctx, ggml_tensor * dst, fattn_kernel_t fattn_kernel, ...);
```

and the launch config (`nthreads`, `nbatch_fa`, `nbatch_K2`, `nstages`, `swz`, …) is *already computed at
runtime* from `ggml_cuda_fattn_mma_get_*(DKQ, DV, ncols, cc, …)` helpers inside the case. The templating
therefore exists to **select** the kernel and to encode the shape/element-size constants — not to make the
launcher faster. That is the gap the deep steps exploit.

A **factory pattern already exists in the tree** for one case:

```cpp
template <int DKQ, int DV, int ncols1, int ncols2, ggml_type type_K, ggml_type type_V, bool band_wide>
fattn_kernel_t ggml_cuda_flash_attn_ext_mma_f16_band_fetch_ahead_kernel() {
    return flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, …>;
}
```

So `S3`/`S4` generalise an in-tree mechanism; they do not invent one.

## F3. Target architecture

Three layers, separated *at TU boundaries* rather than by more templates:

| layer | contents | who includes it | rebuilds when it changes |
|---|---|---|---|
| **kernel shapes** (cold) | `constexpr` helpers and tables a kernel needs: `ggml_cuda_fattn_native_type_from_kernel<>`, `…_tile_use_bf16<>`, the band/`ncols`/swizzle config rows, `FATTN_KV_NATIVE_*` | instance TUs | the kernel set (171) — correct and unavoidable |
| **policy** (hot) | the runtime decision layer: `ggml_cuda_fattn_tile_type[_op]`, `…_kv_pair_native_host`, `…_band_wmma_applies`, the `kv_mixed_*` predicates, every `getenv` reader and its cache | `fattn.cu`, `fattn-tile.cu`, `fattn-vec.cu`, the launcher TU, the alloc/`--fit` path — **never** an instance TU | 2-4 objects |
| **launcher** (hot, after `S3`) | `…_case<>()`, config selection, `launch_fattn<>`, staging sizing | one non-templated TU per family | 1-2 objects |

The invariant the whole campaign enforces, and the thing to check at every re-base:

> **No file on the policy/launcher side may be reachable from an instance TU's include cone.**  Today
> `fattn.cuh`, `fattn-rdna.cuh` and the launcher half of `fattn-common.cuh` all are.

Two consequences worth stating up front:

* `S1`/`S2` do **not** reduce the 171 kernel instantiations — they remove the *policy* files from their
  cone. Kernel-shape edits still cost 171, and that is the feature the delivery sells (native typed reads).
* After `S3`, a per-pair TU is *only* the kernel (plus its factory). That is also the change that makes the
  compile cost of "one more KV pair" a one-off fee instead of a fee re-paid on every policy change.

## F4. The ladder, step by step

Every step is independently shippable, keeps the tree building, and is reversible on its own. The order is
deliberate: cheapest-conflict first, upstream-shaped last.

### `S0` — the instruments and the baseline (no approval needed)

* `tools/rebuild-matrix.sh` — touch a header, dry-run the target, count the objects; restore the mtime with
  a `trap` so an interruption cannot leave a bogus timestamp behind. Works for Makefile and Ninja
  generators through `cmake --build … -- -n`.
* `tools/tu-cost.sh` — replay one TU's command from `compile_commands.json` with the output redirected to a
  scratch dir, and report wall / peak RSS / object size. This is how a per-TU cost is quoted without
  touching the build tree.
* Record the matrix and per-TU costs from the *current release tree* (`MEASUREMENTS.md` §M1/M2), and
  re-run it at every re-cut, so drift in the cone is a number and not an impression.

**Oracle:** the tools reproduce the numbers in `MEASUREMENTS.md` on a second invocation. No gate.

### `S1` — split the policy layer (the 80/20) — **BUILT AND MEASURED, `MEASUREMENTS.md` §M7**

> **CORRECTION (measured 2026-12-13).** The step as first written — "a new `fattn-rdna-policy.cuh` takes the
> runtime half", i.e. a split across two *headers* — **does not reach the oracle**, and the reason is §F2 read
> one level too shallow: `_tile_case<>` and the MMA case are **templates defined in `fattn-tile.cuh` /
> `fattn-mma-f16.cuh`**, and every instance TU *explicitly instantiates* them (`DECL_FATTN_*_CASE`).  The
> launcher is therefore inside the instance TU's cone wherever its header lives, so a header of *inline
> bodies* stays in the cone too.  The bodies must move to a **translation unit**.  Both shapes were built:
> the header-only split measures 178 → 178; the shape below measures **178 → 1**.

Move, without changing a line of logic:

* `fattn-rdna.cuh` keeps **only** what a kernel instantiation needs at compile time: `GGML_CUDA_FA_Q8_CHUNK`,
  `enum fattn_kv_native_type`, `FATTN_KV_NATIVE_PER_OPERAND`, and `ggml_cuda_fattn_native_type_from_kernel<>`
  (a `constexpr` the tile/mma bodies read in `if constexpr`).  685 → 69 lines.  It `#include`s the policy
  declarations header, so no call site changes and **no upstream file is touched**.
* a new `fattn-rdna-policy.cuh` holds the **declarations** only — the 10 predicates the launcher, the
  dispatcher and the two optional-block call sites use (`…_kv_native_type`, `…_tile_kv_native_type`,
  `…_type_pair_compiled`, `…_tile_type[_op]`, `…_kv_pair_native_host`, `…_band_wmma_ncols1`,
  `…_band_wmma_split`, `…_band_fetch_ahead_enabled`, `…_band_wmma_applies`).
* a new `fattn-rdna-policy.cu` holds the **bodies**, moved verbatim, with every `getenv` cache and all the
  design prose that goes with them.  The 10 exported definitions lose `static inline`; the helpers used only
  inside the TU keep it.
* `fattn.cuh`'s kernel-choice predicate is **not** moved: measurement found no policy predicate in it, and
  moving it would have been an upstream `removal`/`signature` seam for no gain.  `S1` therefore has **zero**
  upstream seams — `SEAMS.tsv` stays empty, where the design predicted four `include` rows.

**Oracle, as measured:** line-set equality (578 of the 583 removed lines appear verbatim; the other 5 are two
comments the move made wrong), same-seed greedy text identical (`sha=ad1333a99867` both arms), the
`GGML_CUDA_FA_STAGE_PROBE` dispatch census **byte-identical** on the default and the band-forced arm,
`test-backend-ops -o FLASH_ATTN_EXT` **7763/7763**, `scripts/check-shlib-symbols.sh` green, and
`tools/rebuild-matrix.sh` showing a policy **body** touch rebuilding **1** object.

**Expected (now measured):** policy body edit **178 → 1** object, **4 m 54 s → 1.3 s**; cold build unchanged
(the bodies were a negligible part of a 120 s tile TU); an API edit or a kernel-shape edit still costs the full
set, which is `S3`/`S4`'s business.  **Side effect:** the optional block `0101` must be re-cut —
[`OPTIONAL-INTERACTION.md`](OPTIONAL-INTERACTION.md).

### `S2` — narrow `common.cuh`

`common.cuh` is upstream's catch-all and it is included by 315 objects. Its delivery additions are 1937
lines: device-arch predicates and the per-arch device-table filter, the pool/VMM helpers, env accessors,
the context struct fields.

* Move the **free functions and env accessors** into a delivery header (`common-rdna.cuh` /
  `common-env.cuh`), and add the include to the call sites only.
* Leave the **struct/field** additions in `common.cuh`. A field change is global by nature; pretending
  otherwise is how a campaign like this loses a month.
* First measurement, before any move: how many TUs actually *call* the delivery's additions
  (`rg` over the backend, then confirm with the touch matrix). If the answer is "most of them", the win is
  small and the step is dropped — that is a valid outcome, recorded.

**Oracle:** the same token-stream proof per moved function; the matrix must show a policy edit at the new
header rebuilding only its call sites.

**Conflict surface:** medium — many small additive edits in an upstream file. Keep each one a single line
(`#include` or a move), never a re-expression.

### `S3` — kernel/launcher split, tile family first

* The generator emits, per pair, a **kernel-only TU**: the twelve head-size instantiations exposed as
  `fattn_kernel_t` factory functions (the `…_band_fetch_ahead_kernel` pattern, generalised).
* `fattn-tile.cu` keeps `_tile_case` but resolves the kernel from a small table by `(pair, shape)` at
  runtime; the case function is then *non-templated over the pair*.
* `launch_fattn`'s template parameters that only encode shape/element size (`DV`, `ncols1`, `ncols2`,
  `T_K_stride`, `T_V_stride`) become runtime data. `force_split` stays templated: only the padded GQA-6 fold
  sets it and `INVARIANTS.md` pins the reason.
* Consequence: the launcher is compiled **once per family** instead of once per (pair, shape).

**Oracle:** `test-backend-ops -o FLASH_ATTN_EXT` (the whole matrix, all three settings the mixed-KV gate
uses), `gate-prefill-logits.sh` 0.000000 / 100.000 % on the FA shape, same-seed greedy text, and a **new
dispatch census** (`GGML_CUDA_FA_DISPATCH_CENSUS=1`), because a table lookup that silently falls back to
the old case path would pass every other arm — the §116 non-vacuity rule applied to a dispatcher.

**Conflict surface:** high. `launch_fattn` is upstream's and it is the single most-touched function in the
delivery's FA work. This is the step that [`REBASE.md`](REBASE.md) exists for.

**Expected:** any launcher-side edit 178 → 2-3 objects; per-TU cost down (a tile TU today is 120.6 s / 17.8
MB for one pair × 12 heads, and a large part of that is twelve launcher copies); cold build smaller by an
amount that must be measured, not assumed.

### `S4` — the same for MMA

157 instance TUs, the biggest absolute number and the most variants (band 32/64-column, fetch-ahead,
swizzle, `kv_rows`, `use_sparse`, `bias_indexed`). Same shape as `S3`, plus the band's own kernel factory
already exists and is the template to copy.

**Oracle:** as `S3`, plus the band's own census (`gate-gqa6-fold.sh` for the tile fold, the band rows in
`test-backend-ops`) so a band variant that stopped being selected fails loudly.

### `S5` — upstream, then delete our copy

[`UPSTREAM-PR.md`](UPSTREAM-PR.md). The exit criterion for `S3`/`S4` is a **deletion commit**: when
upstream carries the split, the delivery's table path, its census and its extra TUs go in one commit, and
the seam rows for them are removed from `SEAMS.tsv` in the same change.

## F5. What does not change

* The pair set, the instance count and the `GGML_CUDA_FA_QUANTS` selection mechanism.
* Kernel internals, numerics, launch bounds per instantiation, and every `constexpr` shape table.
* The public surface: no env var is added by `S1`/`S2`; the census in `S3` is a diagnostic
  (`DIAGNOSTIC.md`, not `ENVIRONMENT.md`), default off.
* The staging/alloc decisions (`need_f16_K/V`, the `--fit` reserve) — they move *house*, not behaviour, and
  `INVARIANTS.md` r360's rule (the reserve must ask the launcher's own predicate) is preserved by keeping
  one function and one caller order.

## F6. The pair-cost arithmetic, restated (for the separate add-a-pair decision)

One extra pair today: 1 tile TU + 3 vec instantiations + 21 MMA slices. Measured single-threaded:
tile 120.6 s, MMA slice 14.0-64.7 s, band slice 5.3 s ⇒ **~15-20 min of CPU, ~1 min of wall at `-j16`,
~+25-35 MB of library**. That is the *whole* marginal cost of a pair; the immensity attributed to the pair
matrix is really 7 pairs × the shape list × the delivery's kernel richness. After `S1`/`S2` (and more so
after `S3`), adding a pair stops being a development-speed decision, because unrelated edits stop paying
the 178-object tax.

## F7. Rejected alternatives (already tried in this repo — do not re-derive)

| alternative | measurement | verdict |
|---|---|---|
| one TU for many pairs / one TU for everything | the type axis in the dispatch TU was **509 s of a 538 s build** and gated everything | rejected; the per-pair split *is* the fix (`fattn-tile.cuh:1971`) |
| `__noinline__` on the native loaders (shrink the TUs) | build **236 → 136 s (−43 %)** but a universal **−1.5…2.5 % prefill** (F16 KV too) and −0.3…0.6 % decode | rejected (`archive/work/build-time-regression/`) |
| runtime KV-type dispatch inside the case | object smaller, build **236 → 304 s** — *worse*: one big CFG optimises more slowly than specialised functions | rejected, and it is the reason `S3` moves the *launcher*, not the type chain |
| fewer pairs / `GGML_CUDA_FA_QUANTS` trim / unity TU / PCH | trims the runtime feature set or trades parallelism | none is a policy-coupling fix; `GGML_CUDA_FA_QUANTS=f16-f16` remains the documented *dev-loop* workaround (MEASUREMENTS §M4) |
| ccache only | wiped rebuild **4.2 s** — but a policy edit is *inside* the cone, so all 171 instance TUs miss | necessary, not sufficient (kept as the sanctioned baseline) |

## F8. Risks, and how each is measured rather than argued

| risk | instrument | failure looks like |
|---|---|---|
| the move is not behaviour-neutral | token-stream equality (both passes) + byte-identical objects | a differing token in the `-L`-deduped stream |
| the new dispatch table silently never runs | the `-lv 4` census in `S3` | 0 lines where the op ran |
| a band/variant arm stops being selected | `test-backend-ops` FA matrix + the band census | an arm count lower than the archive's |
| launcher templating was doing real work | per-TU wall *and* `llama-bench` prefill/decode A/B on `S3` | a prefill regression beyond noise on the same tree |
| symbol visibility (new TU boundaries) | `scripts/check-shlib-symbols.sh` | any `undefined symbol:` |
| the re-base cost grows instead of shrinking | `tools/rebuild-matrix.sh` + `SEAMS.tsv` row count, recorded at every hop | a hop that adds seam rows without closing others |
