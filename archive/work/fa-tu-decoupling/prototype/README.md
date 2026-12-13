# prototype/ — the `S1` split, as built, measured, and now FOLDED

> `S2`'s measured artifacts are the sibling [`../prototype-common/`](../prototype-common/) (the three
> transformed files); the artifact ledger is [`../PATCHES.md`](../PATCHES.md).

**Status: FOLDED as r508.**  `patches/` carries this split (blocks `0000`/`0001`/`0004`/`0012`/`0016` were
re-cut; default tree `cc17c612`, tip `23bf92d99`) and `optional/mixed-kv/` was re-cut against it.  The two
patches here are kept because they are the **measured artifact** -- the tree the numbers in
`../MEASUREMENTS.md` §M7 were taken on -- and because `tools/split-policy.py --self-test` verifies the
re-cut transformation against them byte-for-byte.  Do not apply them to a tree that already carries r508.

Two patches, both cut against the **r507 release tree** (`release.json.base` applied, tip `8ab18c02b`).
Nothing here is in `patches/`, `optional/` or a block; `wip/` is never applied.  Measured results and the
correctness evidence: [`../MEASUREMENTS.md`](../MEASUREMENTS.md) §M7.  The optional-block consequence:
[`../OPTIONAL-INTERACTION.md`](../OPTIONAL-INTERACTION.md).

## `S1-policy-tu-split.patch`

3 files, **+680 / −627**: `fattn-rdna.cuh` reduced to the kernel-shape half (685 -> 69 lines),
`fattn-rdna-policy.cuh` (10 declarations, new), `fattn-rdna-policy.cu` (the bodies, moved verbatim, new).

```bash
cd ~/llama.cpp && git checkout <release.json.base-derived tip>
git apply archive/work/fa-tu-decoupling/prototype/S1-policy-tu-split.patch
~/bin/build-llama-rocm          # the new .cu is picked up by the existing `file(GLOB … "*.cu")`
```

Effect: a policy **body** edit goes 178 objects / 4 m 54 s -> **1 object / 1.3 s**.  A policy **API** edit
(the declarations header) and any kernel-shape edit still cost the set — that is `S3`/`S4`'s territory.

## `0101-mixed-kv-onsplit.patch`  — now FOLDED into `optional/mixed-kv/0101-mixed-kv.patch`

Kept only as the re-cut's provenance (it is what the block-level re-cut produced before it was given the
artifact's commit message).  The live copy is the artifact itself.

The `optional/mixed-kv` artifact re-cut onto the split tree: 10 files, **+198 / −11**.  Nine of its ten files
are the shipped `0101`'s hunks unchanged; the policy hunks move into `fattn-rdna-policy.cu`, plus two
declarations in `fattn-rdna-policy.cuh` (one of them a real linkage change —
`ggml_cuda_fattn_tile_kv_mixed_ok` was `static inline` and is now exported, because `fattn-tile.cu` and
`fattn.cu` call it from their own TUs).  It **builds**; its runtime gates (`gate-mixed-kv.sh`, with the mixed
pairs in `GGML_CUDA_FA_QUANTS`) are owed when it becomes a delivery change.

```bash
git apply archive/work/fa-tu-decoupling/prototype/S1-policy-tu-split.patch
git apply archive/work/fa-tu-decoupling/prototype/0101-mixed-kv-onsplit.patch
```

`sha256`:
```
39f1b1081c984044a7b9fccbe3b14eb95d39a87481d294ad297cf81f17f7a510  0101-mixed-kv-onsplit.patch
d3a52f31ab9266043704fc459abeac48d1d1602e49cb196f2761a85271cdd52a  S1-policy-tu-split.patch
```
