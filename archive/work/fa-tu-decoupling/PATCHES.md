# PATCHES — where every artifact of this campaign lives, and how to regenerate it

**Nothing produced by this campaign exists only in a scratch directory or in `/tmp`.**  The shipped patch set is
`patches/` (r509, `release.json`); this directory holds the *measured artifacts* and the *tools* that regenerate
the re-cuts from the previous release's chain, which is what a cold session needs.

## 1. What is shipped, and where

`patches/` + `optional/mixed-kv/0101-mixed-kv.patch` + `release.json` are the deliverable and were produced by the
two re-cuts below.  `release.json` is the single source of truth (`v19-8e821c729-r509`, default tree
`ecf6d15c078f6ca7d36550b96da00ab40a2e99ce`, tip `54f58c195`, optional tree `fb76c562ccd5667c273a1e90d5c2baa2e58d7028`).

**Do not keep a copy of `patches/` in this directory**: a second copy of the deliverable is a drift hazard, and
`release.json` already records every patch's sha256.  Read it with:

```bash
python3 -c "import json;d=json.load(open('release.json'));[print(v,k) for k,v in sorted(d['patches'].items())]"
```

## 2. The measured artifacts in this directory

| path | what it is | sha256 |
|---|---|---|
| `prototype/S1-policy-tu-split.patch` | the **S1** split as measured on the r507 tree: `fattn-rdna.cuh` → kernel-shape half + `fattn-rdna-policy.cuh` (declarations) + `fattn-rdna-policy.cu` (bodies) | `db55883819c32015ff5076a47a416788e54a2681b742adb10ccb78cf3d2d30ee` |
| `prototype/0101-mixed-kv-onsplit.patch` | the **optional `0101`** re-cut onto the S1 tree (folded into `optional/mixed-kv/` in the same change) | `39f1b1081c984044a7b9fccbe3b14eb95d39a87481d294ad297cf81f17f7a510` |
| `prototype-common/{common.cuh,common-rdna-host.cuh,common-rdna-dev.cuh}` | the **S2** transformed trio as measured (318 → 14 objects) — the target the S2 re-cut must reproduce byte-for-byte | — |
| `tools/split-policy.py` | S1 extractor (a `fattn-rdna.cuh` state → the three files) | |
| `tools/recut-s1.py` | S1 re-cut driver: replays the move per rung across the 5 blocks that own the lines | |
| `tools/split-common.py` | S2 extractor (a `common.cuh` state → the two cone headers); `MOVE` is the measured 14-function list | |
| `tools/recut-s2.py` | S2 re-cut driver: 6 blocks + the 17 include lines | |
| `tools/rebuild-matrix.sh`, `tools/tu-cost.sh` | the instruments: objects rebuilt per header, and one TU's cold cost | |

## 3. Regenerating a re-cut from scratch

The re-cuts are **replays**: they read the *previous release's* patch chain and rewrite, per block, the hunks
that move.  Feeding a re-cut tool its own output is refused by a guard (it cost a cycle to learn).

```bash
cd ~/llama-cpp-rdna-boosts
C=archive/work/fa-tu-decoupling

# 0. gate the transformation against the measured artifacts (both must be BYTE-identical)
$C/tools/split-policy.py --self-test
$C/tools/split-common.py --self-test

# 1. the baseline chain: the patch set of the release BEFORE this campaign (r507).  Until r508/r509 are
#    tagged, that set lives in the commit before the r508 fold, `0394552c~1`; once they are tagged, use the
#    tag (`git ls-tree -r --name-only v19-8e821c729-r507 -- patches/`).
mkdir -p /tmp/chain/patches
git show 0394552c~1:release.json > /tmp/chain/release.json
for f in $(git ls-tree -r --name-only 0394552c~1 -- patches/ | grep '\.patch$'); do
    git show 0394552c~1:$f > /tmp/chain/$(basename "$f")
done

# 2. S1, then S2 on top of S1 (each step verifies its own tip)
$C/tools/recut-s1.py --repo /tmp/chain --out /tmp/s1 --proto /tmp/proto3files   # proto3files = the 3 files of prototype/S1-*.patch applied
cp /tmp/s1/*.patch /tmp/chain/patches/
$C/tools/recut-s2.py --repo /tmp/chain --out /tmp/s2 --proto $C/prototype-common
cp /tmp/s2/*.patch patches/

# 3. prove the applied set: the tree must be release.json's, and there must be NO whitespace warning
W=~/.cache/rdna-boosts/regen; rm -rf $W; mkdir -p $W/patches
cp -a scripts release.json optional $W/ && cp patches/*.patch $W/patches/
git clone -q -n --shared ~/llama.cpp $W/apply && cd $W/apply && git checkout -q --detach 8e821c729
RDNA_ALLOW_NEW_TREE=1 bash $W/scripts/apply-all.sh $W/apply $W     # watch for "whitespace" -> 0
git rev-parse HEAD^{tree}                                          # must equal release.json .tree
```

## 4. The traps that cost a cycle each (all now guarded or documented)

1. **`common.cuh` is not a normal file to parse.**  A brace-only scan splits its `#if` regions ("unterminated
   conditional directive"); `split-common.py` tracks preprocessor depth as well as braces.
2. **A rung may hold a PARTIAL construct.**  Block `0000` adds `ggml_cuda_work_alloc_debug() {` and block `0001`
   fills the body.  Moving an unbalanced definition into a new header adds a *construct split across blocks* row
   to `check-block-syntax.py` (76 → 77, which fails); the extractor now refuses to move an unbalanced definition
   at a rung, and the block that completes it moves the whole thing.
3. **Never end a generated file with a blank line.**  `git am` reports it as a whitespace error, and the delivery
   cleaned those deliberately at r495.  Both emitters strip it, and `apply-all.sh` printing
   `warning: N lines add whitespace errors` is a FAIL even when the tree matches.
4. **A `#include` insert must anchor in the file's PROLOGUE at preprocessor depth 0.**  `ssm-scan.cu`'s first
   include block is `#ifdef USE_CUB` (off on HIP) and `gdn-conv.cu`/`mmvq.cu` include kernel headers mid-file; the
   naive "after the first include" rule put a header inside a function (`function definition is not allowed
   here`).
5. **Two trees, not one, during a re-cut.**  The untouched patches must keep applying to the UNTRANSFORMED chain,
   so the driver keeps `orig/` (patch chain) and `xf/` (transformed) and diffs the latter.  Initialising the
   "before" state to `transform(base)` silently drops every include line from the chain.
6. **Gate 38 needs decision rows, and they are scoped to the last TAGGED release** (`v19-8e821c729-r507`), not to
   the working revision — rows written against `r508`/`r509` are ignored.
7. **The r509 re-cuts normalise each block's diff**, so some blocks' `+`/`-` counts move even though the tree does
   not (`ggml-cuda.cu` in `0016`: 8141 → 4032).  Five rows in `patches/FILE-SET-RETIREMENTS.tsv` record that with
   the `git diff` that proves it; do not "fix" the counts by re-expanding the hunks.
