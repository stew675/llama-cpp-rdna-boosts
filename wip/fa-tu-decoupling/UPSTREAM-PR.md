# UPSTREAM-PR — what is upstream-shaped, in what order, and what the delivery carries meanwhile

The point of this file is that **the best re-base cost is zero**, and the only way to get there is for the
split to live upstream. So every step is written so that its delivery-only part can be deleted in one commit
when upstream takes it ([`REBASE.md`](REBASE.md) §R6).

Nothing here is filed yet. A PR is cut only after the step it carries is measured here (`AGENTS.md` →
report before shipping; a PR is a commit that leaves the repo).

---

## U1. Is this even upstream's problem? Yes — measured on their own base

At `8e821c729` upstream generates tile and MMA instances for **one** pair (`TYPES_KV_TILE_MMA = [F16]`) but
the instance TU still instantiates the *launcher* `…_case()`, so upstream's own numbers carry the coupling:
the r6 record in this repo measured a base-vs-delivery TU pair at **6.7 s** (base, `f16-f16`, 0.90 MB) and
the same file at **229 s** (delivery, typed arms, 7.26 MB) — i.e. the base's TU is cheap because it has one
pair, **not** because it is structured well. An upstream `GGML_CUDA_FA_QUANTS=all` build (the 49-pair
product, which upstream supports and is the shape this repo's generator already produces) hits the same wall.
The TU/launcher split is therefore a change upstream can want on its own terms: it makes *their* all-quants
option usable.

## U2. The upstream ask, split into three independent PRs

Each one is self-contained, ordered by "does upstream care", and each has a delivery-side interim in the
step ladder. Neither depends on the delivery's FA policy layer — nothing in these patches mentions RDNA,
`fattn-rdna.cuh`, or a delivery knob.

| PR | content | upstream win | delivery step | delivery interim |
|---|---|---|---|---|
| **P1** | **kernel/launcher split for the tile family**: per-pair TUs expose `fattn_kernel_t` factories; one launcher TU resolves a `(pair, shape)` table; `launch_fattn`'s shape/element-size template params become runtime data | any policy/launcher edit stops rebuilding the tile instance set; the launcher is compiled once per family | `S3` | ours, in a delivery header + a CMake list append |
| **P2** | **the same for the MMA family** (157 slices, incl. band/wide/fetch-ahead, which already use the factory shape) | the big one: `-DGGML_CUDA_FA_QUANTS=all` becomes buildable in minutes | `S4` | ours |
| **P3** | **split `common.cuh`**: move free functions/env accessors out of the catch-all so a policy edit does not rebuild the backend | every backend benefits; independent of FA | `S2` (delivery-only, no PR needed if the delivery is the only one with the hot code) | none |

The order is deliberate: `P1` is small, reviewable and self-justifying with upstream's own `all`-quants
build; `P2` is the same shape at scale once `P1`'s table type exists; `P3` is orthogonal and may never be
worth filing (upstream's `common.cuh` is hot for upstream too, but their churn is their business).

## U3. What the delivery must NOT put in an upstream PR

* Any delivery policy: `fattn-rdna.cuh`'s predicates, the native-read decision, the band/WMMA rows, the
  `GGML_CUDA_FA_*` knobs, `kv_mixed_*`. Those are ours and stay in [`fattn-rdna-policy.cuh`](DESIGN.md) §F3.
* A **behaviour** change of any kind. The PRs are pure code placement plus a runtime-data signature; the
  numbers must be identical (an op-matrix run and a text hash on the unchanged pair set).
* A rename of an upstream symbol, and any change to instance-file naming (see `REBASE.md` §R2.4 — the glob
  is the build's correctness condition, and the r443 defect is what a naming change costs).

## U4. The drop-ours rule (the exit)

When a PR lands upstream, the delivery's matching step is **deleted, not patched around**: the seam rows for
it leave `SEAMS.tsv`, the table/census for it leaves the delivery, and the step's `REBASE.md` row moves to
"upstream-owned". The deletion commit carries, in the entry that records it:

1. the upstream commit that landed it,
2. the before/after `tools/rebuild-matrix.sh` rows (same numbers, now without a delivery file),
3. the gate evidence from the re-cut that first carried upstream's version (`test-backend-ops -o
   FLASH_ATTN_EXT`, `gate-prefill-logits.sh`, one greedy hash, `check-shlib-symbols.sh`).

Until then the delivery keeps **upstream's path compiled and reachable** beside the new one
(`REBASE.md` §R2.3), so a hop that lands an upstream rework of `launch_fattn` has a defined answer: keep
upstream's function, forward from our overload, and let the census prove which path ran.

## U5. Cost/benefit of upstream-first vs delivery-first (`D3`)

| | upstream-first (file now, carry the interim) | delivery-first (land here, offer later) |
|---|---|---|
| next 2-3 hops | our delta is the interim only, in new files; `launch_fattn` untouched until upstream answers | the `signature` seam on `launch_fattn` is ours to maintain through every hop |
| time to a faster loop | slower (review round-trip) | immediately after `S1`/`S2`, which need no PR at all |
| risk | upstream declines, the interim becomes permanent and is *worse* than delivery-first | the delivery accumulates a `launch_fattn` fork that conflicts more each hop |

The recommendation this campaign records (not a decision — `D3` is the maintainer's): **do `S1`/`S2` either
way, they need no upstream answer; treat `S3` as upstream-first** because its whole value is a
`launch_fattn` whose signature upstream owns, and a delivery-held fork of that function is exactly the kind
of seam that gets expensive.
