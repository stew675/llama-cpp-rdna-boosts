# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this
file is stale — fix it before starting.

---

## 0. The one-line state

**The CLIMB IS OVER: every one of the 169 upstream commits is on `rebase-261206/carry` (tip `870d4521e`, tree
`ab818602b`), guard PASS, build green, coherence unchanged.**  **HOP-11 is CARRIED, NOT CLOSED** — its **REQUIRED
final re-cut** was started and **cleanly aborted** (no half-merge left), because the block patches still carry the
hunks D203/D207 deleted and the rung cannot be derived by subtraction alone.  **`patches/` and `release.json` still
describe `r444`** (base `c59af87cb`, tree `e5fa872a`, 19 default patches).  **The next action is the re-cut and
nothing else** (`TODO` #452), then the whole-release ladder, then a HARD STOP before the tag and the fork push — see
§6, *The release stop*: the maintainer runs manual tests first and gives the go-ahead explicitly.

---

## 1. Where things are

| | |
|---|---|
| **campaign** | `wip/upstream-rebase-261206/` — re-base onto the 2026-12-06 snapshot `8e821c729` |
| **carry tip / tree** | **`870d4521e`** / **`ab818602b846f4c18f279747140b6833f518f44a`** (12 HOP-11 commits + 2 carry fixes) |
| **upstream anchor** | `rebase-261206/up` = **`8e821c729`** (the snapshot tip — the climb is complete, nothing past it) |
| **the cut** | `r444` (staged, NOT tagged): base `c59af87cb`, tree `e5fa872a`, deterministic tip `dcbe46b7a` = `release.json.tip` = `rebase-261206/det` |
| blocks | 19 default = 18 official `0000`-`0017` + the temporary `0300`; 2 optional (`0100`, `0101`) |
| **commits carried** | **169 of 169** |
| **coherence reference** | 4B Q8_0, 3 GPU `-sm tensor`, `--seed 42 --temp 0`, no `-lv` → **`sha=1c5d32ac537d`** (unmoved through all 11 hops); 9B Q8_0 1-GPU cross-arch = **`aa6691ba9089`** |
| **the guard's surface** | 7 709 / 1 167 / 12 / 171 / **529** (the 1 167 and 12 are D207's retirement, present on both sides; the env column never moved — the retired name was an argument alias, not an `env` read) |
| delivery repo | this repo; the HOP-11 records are committed.  **Nothing tagged, nothing pushed outside this repo** (authorization stop) |

**Branches in `~/llama.cpp`:** `rebase-261206/carry` (`870d4521e`), `rebase-261206/up` (`8e821c729`),
`rebase-261206/det` (`dcbe46b7a`).  **`rebase-261206/set` is DELETED** (the aborted re-cut); `apply-all.sh` refuses if
it exists, so create it fresh.

**Remote boxes:** `fingon` (gfx1100) / `halo` (gfx1151) are on **`hop11-check` = `5d6301bcb`** with `build-rocm` built
there — one commit behind the carry (`870d4521e`, the `mmvq-moe` skipped-slot guard), which is unreachable on the dense
9B arm they ran, so `aa6691ba9089` stands.  Re-bundle before trusting a **MoE** arm from them
(`git bundle create /tmp/hop11.bundle HEAD --not 7258196bf`).

**Builds:** `~/llama.cpp/build-rocm` = the carry tree (warm, `all`); `~/llama-scratch/build-rocm` = the **HOP-10 tree
`2c7090679`** with this hop's `tests/test-backend-ops.cpp` copied in — the attribution arm for `TODO` #453.

---

## 2. What HOP-11 established (do not re-derive)

1. **D202's amendment is satisfied and needs no change.**  The delivery's CUDA expert cache is still the primary,
   active engine: `gate-gather-mask.sh` reports **141 of 423 gathers served by the fine-grained bitmap** on a
   host-expert shape after the hop.  Upstream's `llama_moe_cache` (`--moe-cache-mib`) stays dormant behind
   `moe_cache_size == 0`.  #158's `upload_experts`/`flush_uploads` sit inside upstream's per-node staging body, which
   the delivery replaced in an earlier re-base with a slot-map `copy()` consult — so they stay unreachable here, exactly
   as `copy_experts` already was.  **No coupling, no shared residency policy** (`TRAPS.md` T-62).
2. **A replacement kernel is invisible to every name-based check** (T-30, again).  Upstream's `d27064223` fixed
   `mul_mat_vec_q_moe` in `mmvq.cu`; the delivery had **moved that kernel to `mmvq-moe.cu`** (block `0006`), so the
   union left the delivery's copy indexing the expert table at `0xFFFFFFFF` for an `id == -1` — a **GPU memory fault**
   in `test-backend-ops -o MUL_MAT_ID`, and the only reason the `mul_mat_id` op matrix is now a hop arm.  Fixed at
   `870d4521e`.
3. **An auto-merge can ADD a duplicate declaration and only the compiler sees it** (`TODO` #449's class, second
   instance): #158 adds `const char * llama_file::path()` beside the delivery's `const std::string & path()`.  Build
   caught it; union = one accessor (`5d6301bcb`).
4. **`num_blocks` is not `n_experts` any more.**  `mmid.cu`'s `expert_bounds[]` writer used `gridDim.x` as a proxy for
   the expert count; upstream's launch adds `n_experts + 1 + zeroing blocks`, so the proxy is wrong.  It now reads
   `n_experts` — and the 512x10 RDNA fast path takes the skipped-slot rule too (an extra bucket that sorts LAST, empty
   tiles, dst zeroing).
5. **A newly REACHABLE case can fail a shape that was always fine** (`TODO` #453): with upstream's CUDA exclusion
   removed, the skipped-slot cases now RUN, and after they have run **two `MUL_MAT_ID` shapes fail only under the
   multi-token verify-graph capture** (`GGML_CUDA_DISABLE_VERIFY_GRAPHS=1` → 1506/1506; the same matrix **minus the
   `skip=1` cases, graphs ON** → 1104/1104).  The kernels are right in every direct launch, and the failing `skip=0`
   shape contains no `-1` at all — a capture-path condition, not the hop's arithmetic.
6. **The re-cut cannot be derived by subtraction where a decision removed the hunk the block carries.**  See §3.

---

## 3. THE RE-CUT — the next session's whole job (`PROCEDURE.md` §6, `TODO` #452)

```bash
cd ~/llama.cpp
git status                                   # MUST be clean: no CHERRY_PICK_HEAD / MERGE_HEAD / hop-range
git checkout --detach rebase-261206/up       # 8e821c729: the pristine tree, NEVER the carry branch
git branch -D rebase-261206/set 2>/dev/null  # a stale one makes apply-all.sh refuse
cd ~/llama-cpp-rdna-boosts
RDNA_BRANCH=rebase-261206/set bash scripts/apply-all.sh ~/llama.cpp ~/llama-cpp-rdna-boosts
```

`apply-all.sh`'s own tree check compares against `release.json.tree` (still r444's), so mid-re-cut it applies and then
exits 1 — **check `git rev-parse HEAD^{tree}` by hand**; the acceptance test is the last step below.

**Where it stopped (2026-12-07).**  Block `0000` conflicts in `src/models/qwen4exp.cpp`, `tests/test-backend-ops.cpp`,
`tools/server/server-context.cpp`.  The T-75 derivation (`git checkout rebase-261206/carry -- <file>`, `git add`,
then `git apply -R --3way --include=<file> patches/<later>.patch` **descending**) reverse-applies `0300`..`0013`
cleanly for `qwen4exp.cpp` and then **conflicts at `0012`** — in the `h_state`/grouped-RMS region, the `mtp_concat`
region and the retired draft-vocab branch.  Those hunks no longer exist in the carry because **D203 adopted upstream's
qwen4exp form verbatim** and **D207 retired the draft-vocab branch**: the patch must be **re-cut to drop them**, which
is the fold-in, not a merge.

**Per-hunk rule (`TRAPS.md` T-63).**  In a reverse-apply conflict, *ours* = the current union, *base* = the block's
post-image, *theirs* = its pre-image.  Resolve to **ours** where the base is a delivery fragment a later decision
dropped (the block then contributes nothing there and its patch loses the hunk), and only move the delta **down** to a
lower-numbered block where the surviving form belongs to that layer (`archive/work/patch-restructure/LAYER-MAP.md` §7).
Never `--ours`/`--theirs` a region; enumerate per hunk.

### The deltas this re-cut must fold into the blocks (HOP-11's addition to HOP-10's table)

| from | what | goes to |
|---|---|---|
| HOP-10 | D207's retirement (the public `mtp_draft_vocab` field, `llama_context::mtp_draft`, the subset machinery, the option + env alias, 4 graph sites, `tests/test-mtp-draft-vocab.cpp`, the dead `#include <mutex>`) | `0010`/`0012`/`0013`/`0016` per file, **plus `patches/FILE-SET-RETIREMENTS.tsv` rows and an `--accept` per name** (`TODO` #451); generated docs go to the last OFFICIAL block that touches `common/arg.cpp`, never `0300` |
| HOP-10 | D203 verbatim (qwen4exp's MTP `eh_proj` + hidden norm read exactly as upstream's two commits) | `0010` |
| HOP-10 | `ggml-cuda.cu`: `use_mmq_few` declared before the delivery's `ne11_mmvf` verify-band rule and ANDed into it | `0004`/`0005` |
| HOP-10 | `qwen35.cpp`/`qwen35moe.cpp`: upstream's `d2t` assert is upstream's line alone | `0012` |
| HOP-9 | `server-context.cpp`: one line re-expressed (`if` → `} else if`) | `0016` |
| **HOP-11** | **`llama-mmap.{h,cpp}`: ONE `llama_file::path()` accessor (the delivery's `std::string` form)** — upstream's `const char *` overload is dropped | `0012` (it owns the loader iface) |
| **HOP-11** | **`mmvq-moe.cu`: the skipped-slot guard** (an `id == -1` zeroes the slot's dst rows and returns) | `0006` (where block `0006` moved that kernel) |
| **HOP-11** | `mmid.cu`'s skipped-slot work + `expert_bounds` from `n_experts`, `mmvf.cu`'s `channel_x >= 0` restructure with the delivery's pragma/fusion inside it, `mmvq.cu`'s `mul_mat_vec_q` guard (no `shared_expert` lane), `ggml-cuda.cu`'s `>= -1` assert + the delivery's comment | `0004`/`0005`/`0006` per the file (check `patches/README.md`'s layer sections) |
| — | `8ac6de4ca` (the d2t stand-down guard) is **subsumed** by D207 — the function it edited no longer exists | – |

### Accepting the re-cut

```bash
git -C ~/llama.cpp rev-parse rebase-261206/set^{tree}      # must EQUAL ab818602b... (the carry tree)
git -C ~/llama.cpp rev-parse rebase-261206/carry^{tree}
scripts/make-patches.sh && scripts/make-release.sh          # never hand-edit release.json
scripts/validate-set.sh
scripts/check-rung-file-sets.py                             # gate 38 — D207's shrunk blocks need decision rows
scripts/check-credit.sh ; scripts/check-gen-docs.sh ; scripts/check-shlib-symbols.sh
scripts/gate-optional-build.sh                              # gate 47: re-cut BOTH optional artifacts on the new tree
scripts/gate-mixed-kv.sh                                    # on that build
```

Then the whole-release ladder (`MANIFESTS.md` → *Release cycle: order, concurrency and cost*), `fork-refresh.sh`
**without** `--push`, and every arm re-anchored on the FINAL tree (`gate-evidence.sh check --tree <final> --gate …`
answers what it still owes).  The revision number comes from the release tags (`git tag --list 'v*-r*' | sort -V | tail
-1`, +1) — never from a flat max over every `rNN` in the docs.

---

## 4. Open decisions and owed work

| what | when | where |
|---|---|---|
| **the re-cut** | now — it is the only remaining structural step | `TODO` #452, §3 above |
| **D207's bookkeeping** (`FILE-SET-RETIREMENTS.tsv` rows, `--accept`s) | at the re-cut | `TODO` #451 |
| **the graph-capture finding** (two `MUL_MAT_ID` shapes, capture only) | a fix or an accepted limitation, the maintainer's call | `TODO` #453 |
| `gate-host-pool.sh`, the MTP four-axis protocol, `check-offline-tests.sh` | the re-cut's ladder (the tree changes anyway) | `MANIFESTS.md` |
| **D206** (`share split` criterion) | still OPEN, still not blocking | `DECISIONS.md` D206, `TODO` #450 |
| `TODO` #414, #444, #446, #449 | unchanged | `TODO.md` |
| **the release** (tag, `fork-refresh.sh --push`, container publish) | after the re-cut + the whole-release ladder, on the maintainer's sign-off | `AGENTS.md` → Pushing policy |

---

## 6. THE RELEASE STOP — pause before the tag and the fork push, always

**Do everything up to and including a green ladder and `scripts/fork-refresh.sh --build --gates` (WITHOUT `--push`),
then STOP and report.**  Do **not** create the release tag, do **not** run `fork-refresh.sh --push`, and do **not**
trigger the container publish (`scripts/container-watch.sh` picks the tag up off-host on `radiance`; publishing it is
the maintainer's call).  The maintainer runs their own manual tests against the prepared tree first, and the tag + push
happen only on an explicit go-ahead in that session (`AGENTS.md` → *Authorization stops*, gate A: a release, a tag, a
push to the fork or a container image publish **never** proceeds on a green ladder alone).

**The pause report must contain, so the tests can be targeted:** the final tree and tip SHAs; `release.json`'s planned
`base`/`tree`/`tip`/counts; the revision number and the tags it was derived from; every gate's verdict **with the tree
it
was recorded against** (`scripts/gate-evidence.sh check --tree <final> --gate …`); every `REPORTED` arm with its
`TODO` handle; the open decisions still awaiting a ruling (D208, `TODO` #453, D206/#450, #414); and the exact commands
the go-ahead will run (`fork-refresh.sh --push`, the tag command, the container sequence and its `--verify-only`).

**Revision number — an OPEN POINT for the maintainer.**  `git tag --list 'v*-r*' | sort -V | tail -1` reads `r383`
locally, because `r444` was a *staged* cut that was never tagged; the campaign's next number is therefore **`r445` by
sequence, `r384` by the tags**.  Ask which, do not infer it.

## 5. Ladder status for the re-cut's session (do not re-buy what is already measured)

Measured on tree **`ab818602b`** and recorded with `scripts/gate-evidence.sh record`: coherence `1c5d32ac537d`,
`gate-prefill-logits` `0.000000` / `100.000 %`, `gate-gather-mask` 10/10, `fa-opmatrix` **7760/7760**, F8
`MUL_MAT` **132/132**, `ADD_ID` **73/73**, `check-gen-docs`, `check-shlib-symbols` (24/24), `cross-arch-text`
`aa6691ba9089`, `check-gpu-faults` clean.  `MUL_MAT_ID` is **PASS on the direct arm** (1506/1506 with
`GGML_CUDA_DISABLE_VERIFY_GRAPHS=1`) and **REPORTED on the capture arm** (`TODO` #453).
`gate-host-pool` **61/61** and `gate-gdn-epi` **PASS** are also on this tree.  **Not yet run on this tree:** the MTP
four-axis protocol and `check-offline-tests.sh` — the re-cut produces a new tree anyway, so the whole-release ladder is
where they are owed.  Note for `gate-gdn-epi.sh`: run it with `GPU_MERGED=0,1,2` here, or the merged arm's 60 GiB Q8_0
model OOMs at load and reads as six fold failures.
