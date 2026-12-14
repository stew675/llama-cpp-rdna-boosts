# WORKLOG — the dated delivery record

**Today's entries are here, newest first.  Every earlier day is in [`archive/worklog/`](archive/worklog/), one
file per day (`WORKLOG-YYYYMMDD.md`, newest first inside the file), and the table at the end of this file indexes
them.**  That keeps the current day in front of you without a second place to look for it, and the record still
has exactly one entry point.

**Recording work.**  Add the entry at the top of this file with the id `YYMMDD.VVV`: `YYMMDD` is the real local
calendar date, and `VVV` is a per-date sequence that increases in file order, so the topmost entry of a day
carries the highest number.  Never invent or extrapolate a future date, and never reuse an id.

**At the first entry of a new day**, move the previous day's entries into
`archive/worklog/WORKLOG-<that day>.md` (file header in the same form as its neighbours) and add its row to the
index below.  That is the whole roll-over: one move, one row.

A reference written `WORKLOG.md` 261124.012 means entry `261124.012` — it is in this file if it is today's,
otherwise look its day up in the index.

## 261213.025 (r513) -- the release actions: tag `v19-8e821c729-r513`, delivery push, fork re-cut (tip `4dcf295bd`, tree `ba30d475`), images left to the worker

**What was published.**  Delivery `main` at `d7a03f5a` with the annotated tag `v19-8e821c729-r513`; the fork's
`rdna-boosts` branch force-pushed after a re-cut at `.base` and checked against `release.json` (tree
`ba30d4750d1f2b0c40aae798246b2258ea976e5f`, tip `4dcf295bd05f76d22e04fc44abfc7acd78576127`,
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same).  The `radiance` watcher
polls for the tag and builds the ROCm 10.2 images off-host (the r512 tag was still its last poll at 20:30, so
nothing has been published yet and `scripts/build-containers.sh --verify-only` is owed once it reports).

**The reference numbers for this tree.**  Greedy text `b065f37593b3` (147 chars, `Qwen3.5 4B Q8_0`, seed 42,
`--temp 0`, `-n 32`, one device); prefill logits **mean KLD 0.000000 / same-top-p 100.000 %** against the
recorded base at the canonical point -- the fold is arithmetic-neutral, which is the whole claim, because the
mixed-pair instances are not compiled.  Both are recorded as evidence on tree `ba30d475` together with
`gate-mixed-kv` (12/12), `gate-optional-build`, `check-offline-tests`, `check-credit` and
`check-shlib-symbols`, so the next release re-runs only what it owes.

**One defect in the fold itself, caught by the block-syntax ratchet, and what it teaches.**  The first cut put
`0101`'s context-gate hunk wholly into block `0012`, including the line
`if (params.type_k != params.type_v && !kv_mixed_native) {`.  That line is not `0012`'s: block `0012` DELETES
upstream's plain form and block `0300` re-adds it, so an added opening brace at `0012` left the rung imbalanced
(the ratchet moved 76 -> 79 across rungs `0012`/`0013`/`0016`) even though the folded TIP tree was already
byte-identical to "r511 default + `0101`" (`ba30d475`).  The correction is the rule: **a folded hunk belongs to
the rung that OWNS the construct's braces**, so the `kv_mixed_native` computation stayed in `0012` and the `if`
line plus its extended message went to `0300`, where the line already lived.  The tip tree did not move
(`ba30d475` again) and the ratchet returned to 76.  `INVARIANTS.md` r513 item 4.

**Release gates, all green on the shipped trees** (recorded in the entry below and recorded as evidence):
`validate-set` `==> OK` (checksums, strict `git am` on a fresh tarball, the `0100` tree re-derived at
`e22b30a2`, Windows portability, credit, block syntax 76, include closure, block closure), rung reconciliation
**0 unexplained** vs `v19-8e821c729-r512`, the `all`-target build at the tip (5 m 01 s), `gate-mixed-kv --build`
**12/12**, `gate-prefill-logits` **0.000000 / 100.000 %**, `check-offline-tests` PASS, gate 47 PASS on
`e22b30a2`, `check-shlib-symbols` **16/16**, `check-credit` **0 debt**.

## 261213.024 (r513) -- optional block `0101`'s CODE becomes the default set's (blocks `0004`+`0012`+`0014`), with the pair list UNTOUCHED: the artifact is gone, `0100` is the only optional block left

**The maintainer's call.**  Promote the mixed-K/V **dispatch** and leave `GGML_CUDA_FA_QUANTS` exactly as it is:
the pairs stay opt-in.  The reasoning is that `--kv-window` is how this delivery compacts a KV cache, so the
alternative (more compiled pairs) is not wanted, while the dispatch costs nothing to carry.

**Measured first, because "fold it in" has two very different prices** (cold `ggml-hip`, `-j 16`,
`-DGGML_CCACHE=OFF`, gfx1201, 16 cores / 32 threads; the record is
`benchmarks/2026-12-13-device-codegen-levers.md`'s family, measured for this decision):

| configuration | device TUs | wall |
|---|---:|---:|
| default (7 diagonal pairs) | 319 | 392.1 s |
| **`0101` applied, pair list unchanged** | **319** | same set -- **free** |
| + `q8_0-q4_0` | 343 | 444.3 s (+13.3 %) |
| + `q8_0-q4_0` + `q8_0-q5_1` | 367 | 503.0 s (+28.3 %) |

`0101` never touched the quant list, so its pair TUs exist only when a build names them.  Folding the dispatch
therefore costs **zero** device TUs, and promoting the pairs would have cost 24 per pair on every consumer's
build and on each of the image's eleven arch libraries.  (This is the same axis `TODO` #473 closed in the entry
below: the codegen is additive per instantiation, and the r508/r509 TU work bought *edit* scope, not *add* cost.)

**Where the code went, and why three blocks.**  `0101` was cut against the tip, so each hunk was folded where its
context lives: the **FA dispatch** (`fattn-rdna-policy.{cu,cuh}`, `fattn-tile.cu`, `fattn.cu`, the two
`fattn-tile-instance-q8_0-{q4_0,q5_1}.cu` pair TUs and the `test-backend-ops` case) into **`0004`**; the **context
gate** (`src/llama-context.cpp`'s mixed-pair exception) and the probe's `KVV` env into **`0012`**; the
**generator** (`generate_cu_files.py`, which only has its typed-instance structure after `0014`'s refactor) into
**`0014`**.  Two hunks needed hand resolution at the 0004/0012 states (the generator's pre-refactor form and the
0012-era rejection block), and the fold's check is the TREE, not the diff: the folded tip is **`ba30d475`**,
byte-identical to the r511 tree of "default + `0101`", and the cumulative tree with `0100` is **`e22b30a2`**,
r511's own cumulative value -- two independent routes to the same pair of hashes.

**What changes for a consumer: nothing behavioural.**  The dispatch is compiled; no mixed instance is, so the
context gate still refuses every mixed pair on a release build and the default text/KLD path is untouched
(measured: **mean KLD 0.000000 / same-top-p 100.000 %**, gate-prefill-logits at the canonical point).  What
changes is the maintenance: the artifact no longer needs a per-release re-cut, a two-tree re-derivation and its
own gate row, and a future pair decision is a one-line `GGML_CUDA_FA_QUANTS` change rather than a block or an
artifact.

**The artifact is deleted, not stubbed.**  `optional/mixed-kv/` is gone (`git rm -r`), `n_optional` is 2 -> 1, and
`0100` is the only optional block.  `patches/FILE-SET-RETIREMENTS.tsv` carries the decision row (the rung
reconciliation reports **0 unexplained, 1 explained by a decision row, 0 loss / 0 shrunk** against r512), and the
credit register moved @mjohanning99's PR #312 row from `optional/mixed-kv` `co-author` to block `0004`
`register` -- the r383 rule for a layer block.

**Gates** (all PASS, evidence recorded against the trees they were run on):

| gate | result |
|---|---|
| `validate-set` | `==> OK` -- 20 default + 1 optional checksums, strict `git am` on a fresh tarball, optional trees re-derived (`0100` alone -> `e22b30a2`) |
| rung reconciliation (gate 38) | **0 unexplained** vs `v19-8e821c729-r512`; the artifact's disappearance is the decision row |
| whole-set build at the tip | `all` target, 5 m 01 s warm-path (the folded FA TUs and their dependents recompiled) |
| `gate-mixed-kv.sh --build` | **12/12** on the variant build (7 diagonals + the two mixed pairs): op matrix 7750/7750 default, 7734/7734 in the `MIXED=0` and `NATIVE=0` arms, W=1..8 purity for q8_0/q8_0 and both mixed pairs, three text arms, both refusals, journal clean |
| `gate-prefill-logits` | **mean KLD 0.000000 / 100.000 %** -- the fold is inert without the pairs |
| `check-offline-tests` (gate 49) | `OFFLINE_TESTS=PASS` -- the tree's own `test-kv-cache` still asserts the refusal outside the one native form |
| `gate-optional-build` (gate 47) | `OPTIONAL_BUILD=PASS` on the cumulative tree `e22b30a2` (one artifact now), 16 libraries resolve |
| `check-shlib-symbols` | **16/16** on the folded tree |
| `check-credit` | 56 handles covered, 127 rows, **0 debt** |

**Docs.**  `AGENTS.md` (the optional set is `0100` only; the gate row now says why a release build cannot run the
mixed-KV gate), `README.md` / `MANIFESTS.md` (gate 7 rewritten: the path is default-set code reachable only on a
build that lists the pair; gate 47 now covers one artifact), `patches/README.md` (the amendment section below the
block index + block `0004`'s gate line), `optional/README.md`, `ENVIRONMENT.md` / `DIAGNOSTIC.md` (the
`GGML_CUDA_FA_KV_MIXED` entry), `scripts/README.md` and the four gate/tooling headers.  PR #491 itself is NOT
part of this change: its three patches are the *pair* decision (K8V4 promotion + the `qwen4exp` QSA lift + the
`--kv-window` asymmetric geometry), and the maintainer reviews that separately.

## 261213.023 (r512) -- `TODO` #473 retires: all three build-cost levers measured, and none of them is a lever (the opt level is a PREFILL decision, and a TU split cannot shorten a build)

**What the item asked and what it got.**  #473 named three levers on the per-TU device codegen cost: the
`-j`/memory curve (zero risk), a device opt-level A/B (perf ladder owed), and monolithic-TU splitting
(structural).  All three are now measured on the r511 tree and the item closes with numbers:
`benchmarks/2026-12-13-device-codegen-levers.md`.

**The premise is refuted first, because the premise is what made lever 1 look free.**  The item predicted ~48 GB
of RSS at `-j 24` against 46 GiB of RAM and a 1.8 GiB tmpfs image per TU competing with the page cache.  Cold
`ggml-hip`, 319 TUs, `-DGGML_CCACHE=OFF`: `-j 8` 739.3 s / 5 734 s CPU, **`-j 16` 392.1 s / 5 892 s**,
`-j 24` 368.3 s / **7 861 s**, and `-j 24` with `TMPDIR` on xfs 373.1 s / 7 866 s.  Peak RAM 20 GiB with
**70 GiB still available**, in-flight tmpfs images ~2 GiB in total.  So `-j` is not memory-bound and `TMPDIR` does
not need to leave tmpfs; the only real effect is **SMT** -- `-j` = the physical core count (16 here) gives the
same wall within 6 % for a quarter less CPU.  The image build's `-j$(nproc)` is measured-safe, so nothing in
`.devops/` changes; the guidance went to `BUILDING.md` -> *Build parallelism*.

**Lever 2 is the decisive one, and it is a refutation.**  `-O1` (via the item's own allowed form,
`-DCMAKE_HIP_FLAGS_RELEASE="-O1 -DNDEBUG"`) cuts the cold backend **392.1 -> 298.7 s (-23.8 %)**, and costs
**dense pp512 8386.59 -> 1628.19 t/s (-80.6 %)**, pp2048 7332.61 -> 1568.20, **MoE 35B-A3B pp512 4240.91 ->
1348.39 (-68.2 %)**, tg128 -2.6 % / -1.9 %.  The op oracle localises it: `MUL_MAT` q8_0 prefill shapes read
**82.85 -> 12.57** and **79.53 -> 12.86 TFLOPS** (mmq -- `-O1` does not run LLVM's loop unroller, so the
hand-unrolled GEMM loses its schedule) while the decode shape (`n=1`, mmvf) is unchanged at 930.28 -> 928.56
GFLOPS.  **And the arithmetic does not move**: the prefill-logit gate reads **mean KLD 0.000000 / same-top-p
100.000 %** against a base recorded from the `-O3` build, and same-seed greedy text is identical
(`b065f37593b3`, 147 chars, both arms).  That is the finding worth keeping: an opt-level change can be decisive
for performance and **invisible to every text gate** -- the oracle is `llama-bench` or an op-level census.
`-O2`'s 7 % (item-measured 239.4 vs 256.7 s per TU, identical object size) is not a lever and still owes the
ladder, so the device opt level stays `-O3`.

**Lever 3 is refuted too, and the shape is the interesting part.**  `mmvf.cu` split along its 32-case
`ncols_dst` dispatch, same command line, cold: whole **257.8 s**; halves 90.4 + 170.7 = **261.1 s (+1.3 %)**;
quarters 38.2 + 58.1 + 79.6 + 95.6 = **271.5 s (+5.3 %)**.  The cost is **additive** with a ~4.6 s per-TU fixed
overhead, so this backend's device LTO has no superlinear term to reclaim: a split buys incremental rebuild
scope and tail parallelism (longest piece 95.6 s against 258 s), and at `-j 16` the cold build sits only 24 s
above its `sum/j` bound, so the tail was not even binding.  The 32 cases are **reachable**
(`MMVF_MAX_BATCH_SIZE_FLAT` = 8 x the 4-column hc/flat form), so this is not an `#411`-class dead-instance prune
either.

**Also checked, so nobody re-derives it.**  There is no cross-TU device link (no `-fgpu-rdc`), so "one fat chonk"
is per-TU O3 codegen, not a link of 319 objects: dynamic loading changes nothing about the compile cost, and the
one place the tree already splits libraries (`GGML_BACKEND_DL`'s per-arch `libggml-hip-<arch>.so`, shape B) splits
at the *backend* boundary, which is a deployment shape rather than a codegen one.

**Delivery change: none to `patches/`.**  `BUILDING.md` gains the measured parallelism/opt-level guidance and a
pointer to the record; `INVARIANTS.md` r512 carries the five facts; `TODO.md` loses the row and its section (the
item is retired, not parked: `#474` is still the next free handle).  Re-entry for the axis: a compiler-side change
to how the device LTO step is scheduled (a `ThinLTO` device path needs `-fgpu-rdc`, i.e. a whole-program device
link this build does not have), or an opt level that does not disable unrolling.

## 261213.022 (r511) -- the release actions: tag `v19-8e821c729-r511`, delivery push, fork re-cut (tip `0a1b92307`, tree `bc285e2d`), images verified

**What was published.**  Delivery `main` at `7d49c304` with tag `v19-8e821c729-r511`; the fork's `rdna-boosts`
force-pushed after a re-cut at `.base` and checked against `release.json` (tree `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2`,
tip `0a1b92307a0359386c6a9b378edd7485e2ca6258`, `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha`
reads the same); PR #498 answered with the assessment and the delivery's part, then closed as folded.

**The images, built off-host by the `radiance` watcher.**  Polled the tag at 17:10 and pushed it at 17:15 (`ROCm 10.2`
line only, per the 2026-12-02 ruling).  `scripts/build-containers.sh --verify-only` on the primary box: **all 6 expected
tags resolve** and every moving tag carries this release (`full-rocm-10.2`, `full-rocm-10.2-8e821c729`,
`full-rocm-10.2-v19-8e821c729-r511`, `rocm-10.2`, `rocm-10.2-v19-8e821c729-r511`, `latest`, all at
`sha256:67ebe431adf0`), no STALE / MISSING / UNKNOWN row, and the published `full-rocm-10.2-v19-8e821c729-r511` image's
own `libggml-multi-ar.so` grades against its arch label for **all eleven** architectures (gfx1030/1100/1101/1102/1103/
1150/1151/1152/1153/1200/1201) -- the r463/r467 class, where a one-architecture module shipped under six perfectly
resolving tags.

**One operational note, recorded because it cost time twice.**  The verify's pull of the full image on the primary box
stalled with a FLAT staging dir and no network traffic (the r479 symptom this script's own header describes); it did
eventually complete, and the second run read the local image.  The tag table alone is available without the pull, so a
stalled pull never blocks the tag-resolution half of the check.

## 261213.021 (r511) -- PR #498 folded: the slab peer-copy query answers for both endpoints, in physical ordinals, and names every copy it stages (block `0016`)

**The set.**  Still 19 official + 1 temporary = **20 default** blocks, plus the two optional artifacts; no block was
created, renumbered or split.  `release.json` (derived, `make-release.sh`): base `8e821c729` (base tree `746e9b3cf3`),
**tip `0a1b92307`**, **tree `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2`** (r510 was `14c57385`), optional tree
`e22b30a2dc6851836a67c470f141556c3c40c71c`, release **`v19-8e821c729-r511`**.  Block `0016` alone moved: the fold is
the slab peer-copy query, its four scheduler-copy call sites, and the census (three files in the tree,
`ggml-cuda-slab.cu` / `ggml-cuda-vmm.h` / `ggml-cuda.cu`).  `check-block-closure.py` reads **11 violations before and
after** (the ratchet is 32), and the rung reconciliation reports **0 unexplained, 0 new** against r510.

**What the contribution is.**  Contributor PR #498 (`@zhq445078388`, the follow-up to their own #496): on Windows 11
2x R9700 with `GGML_CUDA_SLAB=1 -sm layer -ncmoe 48`, `dev=0` mapped a 28.69 GiB OWNER-ONLY slab while `dev=1` fell
back to plain `cudaMalloc`, and the first cross-device copy died in `amdhip64_7.dll!hipMemcpyPeerAsync() + 0x5A`
(`0xC0000005`).  Three defects in `ggml_cuda_slab_peer_copy_ok()` and its call sites, all verified here by reading the
r510 tree, and **two of them are not platform-specific**:

1. the query tested the DESTINATION range only, so `slab -> plain` slipped past `!in_slab` with an ungranted slab
   pointer as the SOURCE; and its `pending` set was built from the LOGICAL `g_slabs[]` index while the masks it is
   intersected with (`s.peer_mask`, and `granted` in `ggml_cuda_vmm_map_phys()`) carry PHYSICAL ordinals.  This box
   serves exactly its three R9700s, so the two coincide here -- which is why it never showed -- and a per-arch-library
   set (r401) is where they do not;
2. `ggml_backend_cuda_buffer_cpy_tensor_n` had no guard at all, the one scheduler-copy site of four without it;
3. the foreign-library path passed `ggml_cuda_peer_copy_staged(dst_ctx->device, ..., src_physical, ...)`, whose
   parameters are `(src_device, dst_device)` -- the D2H on the destination and an H2D on a FOREIGN physical ordinal,
   which `ggml_cuda_set_device()` asserts on.

**Assessment.**  Nothing refuted: their root cause, their fix and their crash/fix A/B reproduce as code reading, and
their "3-arch compile, 0 new warnings" claim reproduces on gfx1201 (10 warnings before the change and 10 after, none
in the changed TUs).  **What does not transfer is the evidence model**: every arm they have is Windows, and the class
is in shared code that the delivery ships on Linux, so the Linux record had to be built here.  It is a
**neutrality** record, and that is a property of this box rather than a gap: 2 devices arm a slab on both cards with
complete grants (the query answers `true` in both builds), 3 devices arm all three with refused grants
(3 of the 6 ordered grants; the masks come out `{0,1,2}` / `{0,1}` / `{2}`, intersection empty) where the pre-existing
process-wide clause already answered `false` in both builds -- so **the asymmetric configuration the fix answers cannot
be constructed here**, and its evidence stays theirs.  Recorded as a fact, not a TODO: `INVARIANTS.md` r511 item 3.

**The delivery's part (four changes on top of the submission, in the same commit).**

1. **A census, because the class had no oracle.**  A wrong "no" only costs a pinned-host round trip, so no text hash
   and no existing census can see the decision.  `-lv 4` now prints one line per `(src, dst)` physical pair
   (`granted 0x.., needed 0x..`), latched per pair.  Non-vacuity measured both ways: the 3-device slab arm prints it
   (`granted 0x0, needed 0x7`), the 1- and 2-device arms print **nothing** (grants complete, copies direct).
   `DIAGNOSTIC.md` §1.3.
2. **`cpy_tensor_n`'s staged branch drains its own device.**  The submission restored `dst_ctx->device` (the entry
   device) after staging, but the H2D was queued on `dst_ctx_i`'s per-thread stream and `ggml_backend_tensor_copy_n`
   only requires a shared BUFT -- `dsts` may span devices, and the function-level `cudaStreamSynchronize` then does
   not cover the copy it just made.  It now synchronizes on `dst_ctx_i->device` and restores the entry device.
3. **The prototype and all four call sites land in ONE rung.**  `ggml_cuda_slab_peer_copy_ok()`'s body is `0001`'s
   text, but splitting the prototype across rungs while three callers keep the old signature would leave every rung
   in between holding a prototype its callers do not match.  `0001`-`0015` therefore keep the old signature everywhere
   and `0016` -- which introduces three of the four call sites, the staged helper and the async guard -- carries the
   whole contract.
4. **The definition's comment no longer says "destination".**  The submission updated `ggml-cuda-vmm.h`'s comment and
   left slab.cu's, which is the same "prose stale where the code is right" pattern the r506 review named for this
   contributor.

**The ladder, on tree `bc285e2d`** (`scripts/gate-evidence.sh`, gate names below):

| gate | result |
|---|---|
| `validate-set` | `==> OK` -- checksums, fresh-tarball strict apply to `bc285e2d`, block syntax **76 = the ratchet**, closure 11 (unchanged), Windows portability, both optional artifacts still apply strictly |
| rung reconciliation (gate 38) | **0 unexplained** -- 22 blocks / 1441 files / 241 defines / 661 envs / 18 options identical to r510, 0 moved, 0 new |
| coherence, 6 arms | one hash each against the **r510 build**: 4B and 27B dense 3-device `-sm tensor` (`7e6229b260f6`, `da2e2d192e21`), 35B-A3B `-ncmoe 48` at 1 device and 2/3-device `-sm layer` and 2-device `-sm tensor` (`461ca8cd0e88`) |
| the new census | fires on the 3-device slab arm (`peer copy 0 -> 1` / `1 -> 2`, `granted 0x0, needed 0x7`) and is **absent** on the 1- and 2-device arms (the negative control) |
| `gate-prefill-logits` | **PASS** -- `0.000000` / `100.000 %` at the canonical point **and** at 3-device `-sm tensor`, bases recorded from the **r510** build |
| `gate-host-pool` (gate 21) | **PASS** -- **61/61** checks, 14 arms on the Flash-Next host-expert shape (a live slab): `ref`/`dio`/`nodisk`/`fail`/`late`/`sink`/`sinkfail`/`pinlate`/`pin0`/`qd1`/`bulkbuf`/`cacheoff` all read `83d058e8af9c`, the `tsplit` pair `e8e834bc572a`, takeover `0` under both fill faults, kernel journal and every arm log clean |
| gate 47 `gate-optional-build` | **PASS** on the re-cut cumulative optional tree `e22b30a2` (2 artifacts, `all` target) |
| `check-shlib-symbols` | 16/16 libraries resolve every symbol |
| `check-credit` | 57 handles covered, 127 rows, 0 debt |

**Why these and not the whole catalogue.**  A changed patch artifact owes `validate-set` + the rung reconciliation (both
in the set run); a copy-path/slab change owes the coherence arms on the shapes that reach it, the prefill-logit point
(a cross-device copy sits in the tensor-split path) and gate 47 when the optional tree moves (it did, with the default
tree).  No kernel, fusion, option, policy or decode path moved, so the MTP four-axis protocol, `gate-lora-fusion`,
`check-offline-tests` and `check-gen-docs` are not owed -- and the census, not a text arm, is what grades this class.

**One thing left as it is.**  `ggml_cuda_slab_peer_copy_ok()` still knows nothing about VMM **regions** (r506 item 3),
and the submitter's follow-on observation (`-sm tensor` + `GGML_CUDA_SLAB=1` on WDDM still access-violating in
`ggml_cuda_rows_to_host`, plus an OOM at the default reserve when both cards map slabs) is untouched by this PR.  Both
are recorded in `INVARIANTS.md` r511 rather than filed: the first is unmeasurable here, the second is a Windows-only
path with no Linux instrument, and the slab's Windows default stays `0` (r493).

## 261213.020 (r510) -- "does either MMB arm speed up a MoE?" measured on `Qwen4-35B-A3B Q8_0`: yes, by a third of the dense delta, at 30x the cost

**The question, answered with a measurement rather than a projection.**  Both lossy prefill arms are dense-GEMM
arms, so a routed expert's `MUL_MAT_ID` is out of reach and the census says exactly how much is left: 3 devices
`-sm tensor`, `-b/-ub 4096`, the arm serves **566-574 dense GEMMs + 78 fused GLU pairs per rank** with
`fallback=60(shape=m_lt_128)` (attention projections, the shared expert, the per-layer embeddings).

| arm | `pp2048` (library default) | `pp2048` (`HIPBLASLT=0` pinned) | mean KLD | same-top-p |
|---|---:|---:|---:|---:|
| default | 4862.84 ± 30.95 | 4402.90 ± 119.86 | 0 | 100 % |
| `MMB_FP8=1` | 4946.02 ± 30.52 (**+1.7 %**) | 4760.23 ± 6.01 (**+8.1 %**) | 0.051605 | 88.745 % |
| `MMB_I8=1` | 5011.79 ± 33.95 (**+3.1 %**) | 4921.04 ± 26.98 (**+11.8 %**) | **0.030049** | **93.098 %** |

KLD point: `--device 0,1,2 --sm tensor`, ctx 512 / 10 chunks / `-ub 2048`, base recorded from the **r509
release build** (base PPL 7.9135); the default arm reads `0.000000 / 100.000 %` against it, so the point is not
vacuous.

**Why the arithmetic is what it is, in both columns.**  The speed side is +3.1 % (product) / +11.8 % (pinned)
against the dense 27B's +29.0 / +74.3 / +33.2 %, because most of a MoE's prefill FLOPs are in the routed
experts, which neither arm touches.  The cost side is **30x worse** than the dense `Q8_0` row (0.030049 against
0.000833) and the E4M3 arm's 0.051605 / 88.745 % here is the same phenomenon at a larger amplitude -- it agrees
with the 0.047-0.049 / ~88 % already on record for r503.  The mechanism is the router, not the kernel: a MoE's
top-k is a near-tie by construction, so a small logit perturbation flips an **expert** instead of nudging a
token, and the divergence is amplified where a dense model absorbs it.  This is the same class as
`GREEDY-PURITY.md`'s near-tie findings and it is why an approximate arm must never be quoted from one shape to
another.

**Recorded where a consumer will read it** (`ENVIRONMENT.md` §10.4 and
`benchmarks/2026-12-13-pr497-mmb-i8.md`), not filed as an item: it is a measured property of both arms, not a
defect, and the actionable statement is "do not read the dense 27B rows as a MoE expectation".  The delivery is
unchanged -- **no artifact moved**, so `validate-set` and gate 38 are not owed, and this rides r510 rather than
opening a revision.

## 261213.019 (r510) -- PR #497 assessed and folded: a SECOND lossy prefill opt-in (`GGML_CUDA_MMB_I8`) in block `0006`, with the measurement that settles why it can never be a default

**The set.**  Still 19 official + 1 temporary = **20 default** blocks, plus the two optional artifacts; no block
was created, renumbered or split.  `release.json` (derived, `make-release.sh`): base `8e821c729` (base tree
`746e9b3cf3`), **tip `a8dc3bb62`**, **tree `14c5738522ef3ce6cd9ac8e306c497b92456e5f2`** (r509 was `ecf6d15c`),
optional tree `6ed9409d5fc5d0348c3cab699510ec610efeb6c0`, release **`v19-8e821c729-r510`**.  Block `0006` alone
moved: the submission adds lines only to `mmb.cu` (+669/-12) and every symbol is `0006`'s own, so no later
block's hunk shifted and `check-block-closure.py` stays clean.

**What it is.**  Contributor PR #497 (`@zhq445078388`, the author of the `MMB_FP8` arm this one sits beside):
an opt-in RDNA4 dense prefill path that rotates BOTH operands along `K` with an orthogonal in-register 256-point
Walsh-Hadamard transform, quantizes `1x256` symmetric signed `int8`, and runs `v_wmma_i32_16x16x16_iu8`
(`317.7` TOPS on `gfx1201`), plus a fused `gate+up+SwiGLU` tile, over all six quantized dense layouts.

**Why it cannot be default-on, and why it is still worth shipping.**  Assessed against the SAME exact base at
ctx 512 / 10 chunks / `-ub 2048`, 1 device, `ROCBLAS_USE_HIPBLASLT=0`:

| 27B | exact | `MMB_FP8=1` (r503) | `MMB_I8=1` (this) |
|---|---|---|---|
| `Q8_0` | 0 / 100 % | 0.007219 / 94.471 % | **0.000833 / 97.569 %** |
| `Q6_K` | 0 / 100 % | 0.007471 / 94.157 % | **0.000915 / 98.000 %** |
| `UD-Q4_K_M` | 0 / 100 % | 0.008889 / 95.176 % | **0.002775 / 97.804 %** |
| `UD-Q5_K_M` | -- | -- | **0.001692 / 97.922 %** |
| `IQ4_NL` | -- | -- | **0.000821 / 98.627 %** |

8.7x / 8.2x / 3.2x closer to exact than the arm we already ship, and **still under the `98.0 %` default floor
at two of three points** (the `Q6_K` point is a tie at the floor).  Their own exact-integer `1x32` arm -- the
weight error removed entirely -- still read `98.00 %` on `Q8_0`, so the residual is the 8-bit **activation**
quantization and no affordable rescale granularity buys the margin; "tune it until it clears" was therefore not
offered as a follow-up.  Speed `pp2048`, 1 device: **+29.0 / +74.3 / +33.2 %** over the default, i.e.
`-4.3 / +9.0 / -1.5 %` against `MMB_FP8`.  So the delivery now ships TWO documented-lossy prefill arms as two
points on one trade-off curve (`INVARIANTS.md` r510), both opt-in, neither ever a default.

**Assessment of the submission's claims.**  Nothing was refuted and the headline was CONSERVATIVE: their
"2.6x-7.3x lower KLD than `MMB_FP8`" reproduces as 3.2x-8.7x here.  Everything they claimed about the contract
reproduced -- default arm byte-identical, `MMB=0` subordinate, sub-`MIN_T` inertness, fused-vs-unfused chain
equivalence (their `0.000001 / 99.961 %` measures `0.000000 / 100.000 %` here), 3-arch compile with zero
warnings, per-rank census on 2- and 3-device `-sm tensor`.  Two numbers are FILE/platform facts and are recorded
as theirs: their `+55.5 %` `Q4_K_M` row (a pure `Q4_K`+`Q6_K` file; this box's `UD-Q4_K_M` is a dynamic quant
this arm routes MORE of, so the mix moves it) and their Windows same-top-p offset (which made their purity
verdict more pessimistic than ours, not less).

**Default-path neutrality is measured, not assumed.**  `gate-prefill-logits.sh` on the canonical point with the
base recorded from the **r509 release build**: **mean KLD `0.000000` / same-top-p `100.000 %`**.  The gate also
asserts the greedy text against the pre-amendment binary (`build-r509`), which is identical run to run.

**The ladder, on tree `14c57385`** (recorded with `scripts/gate-evidence.sh`):

| gate | result |
|---|---|
| `validate-set` | `==> OK` -- checksums, fresh-tarball strict apply to `14c57385`, block syntax **76 = the ratchet**, closure clean, Windows portability, both optional artifacts still apply strictly |
| `gate-mmb-i8` (new) | **PASS** -- 22 passed / 0 failed / 2 skipped: default arm stable and identical to `I8=0` AND to the pre-amendment build, no census line; `I8=1` fires (397 gemms / 63 GLU pairs); `I8_GLU=0` reads `glu=0 glu_pairs=0` with `dense` 271 -> 397; `MMB=0` stops it (`mmb=0 gemms=0 mmb_off=304`) and restores the text; fused-vs-unfused `0.000000 / 100.000 %`; sub-128-token inert; 5 cost rows; `gfx1151` and `gfx1100` **runtime** inertness paid on `halo` and `fingon` (text identical, `gemms=0` with `non_rdna4=304` / `152`); 2- and 3-device `-sm tensor` census per rank; GPU fault scan clean |
| `gate-prefill-logits` | **PASS** -- `0.000000 / 100.000 %` (above) |
| gate **47** `gate-optional-build` | **PASS** on the cumulative optional tree `6ed9409d` (all target, 2 artifacts) |
| `check-shlib-symbols` | **16/16** libraries resolve every symbol |
| `check-credit` | 56 handles covered, 0 debt rows |

**Why these and not the whole catalogue.**  `AGENTS.md` -> *Pick the gate*: a changed patch artifact owes
`validate-set` + the rung reconciliation (both inside the set run); a lossy MMB opt-in owes its cost-record gate
(new, and it is the row this change added to the pick-the-gate table); a prefill kernel owes the prefill-logit
point; an optional artifact whose default tree moved owes gate 47.  No runtime policy, `arg.cpp` option or
generated doc moved, so `check-offline-tests`/`check-gen-docs` are not owed.

**Two instrument defects found and fixed in the change in flight** (not filed): the new gate initially read
census fields with a whole-log `grep -o` and picked up `MMB_CFG`'s own `glu=1` for the block's GLU fuser, which
made `I8_GLU=0` look like it had not stood down while the behaviour was correct; and its `-lv 4` census run was
being compared as a text arm, which `-lv 4` is not by definition.  Both are fixed in the gate and the first is
recorded as a fact in `INVARIANTS.md` r510.

**Not carried, and not filed.**  The open question this campaign raises -- whether an int8-WMMA *prefill* tile
with per-32 rescales and no rotation (exact integer arithmetic, so a reduction-order question, not a purity one)
beats the delivery's VALU MMQ -- is a different experiment than this PR and is the maintainer's to schedule.  No
`TODO` item was created for it.

**Release actions.**  Delivery commit + annotated tag `v19-8e821c729-r510`; the `wip/` campaign record archived
to `archive/work/rdna4-fwht256-iu8-dense-r510/` (the artifact is promoted, so no stub is left behind, and the PR
itself did not land as `wip/`); `scripts/fork-refresh.sh --push` re-cuts the personal fork's `rdna-boosts` branch
at `.base` and pushes it (`--force-with-lease`, target `git@github.com:stew675/llama.cpp.git`) with tip
`a8dc3bb62` = `release.json.tip`; the container images build off-host from the tag by the worker watcher.

## 261213.018 (r509) -- the release: tag `v19-8e821c729-r509`, the ladder on tree `ecf6d15c`, the fork re-cut (tip `54f58c195`), and the `fa-tu-decoupling` campaign closed at `S2`

**Nothing outstanding: this is the cut that lands `261213.014`-`261213.017`.**  Rows 014/015 are the `S1`/`S2` code
moves and their block re-cuts, 016 is `S2`'s fold, 017 closes the campaign.  `release.json` is derived, not typed
(`make-release.sh`), and it has not moved in this entry: **the tag records the tree the set already had.**

**The set.**  19 official + 1 temporary = **20 default** patches, plus the two optional artifacts.  `release.json`:
base `8e821c729` (base tree `746e9b3cf3`), **tip `54f58c195`**, **tree `ecf6d15c078f6ca7d36550b96da00ab40a2e99ce`**,
optional tree `fb76c562ccd5667c273a1e90d5c2baa2e58d7028` (`n_default` 20, `n_optional` 2).  **No block was created,
renumbered or split** in r508/r509 -- both steps are pure code moves inside blocks the delivery owns, which is what
keeps the seam register empty.

**The ladder, on tree `ecf6d15c`** (every row recorded with `scripts/gate-evidence.sh` against that tree; `check` now
answers `ok` for all of them):

| gate | result |
|---|---|
| `validate-set` | `==> OK` -- checksums, fresh-tarball strict apply to `ecf6d15c`, gate 38 reconciled inside it, block syntax **76 = the ratchet**, closure 11 within the ratchet of 32, Windows portability clean, both optional artifacts still apply |
| `check-rung-file-sets` (gate 38) | whole set vs **`v19-8e821c729-r507`** (the last TAGGED release, which is what the decision rows are scoped to): **0 unexplained** -- 0 loss / 0 gone / 0 shrunk, **9 explained by decision rows**, 19 moved, 0 new |
| `gate-prefill-logits` | **mean KLD 0.000000 / same-top-p 100.000 %** against the gfx1201 base at the canonical point (27B Q8_0, ctx 512, ch 40, 1 device, layer split) -- the moves are arithmetic-neutral |
| `gate-spec-purity` | **PASS** -- `plain == draft-mtp` byte-identical on **q8_0 and bf16** at 3 devices `-sm tensor`, manifests A/B plus all **8** four-axis arms, with the draft-rate non-vacuity at ~2.3x; the width probe reads worst maxdiff **0** on the flat AND the 256-cell boundary prefix for both caches |
| `check-shlib-symbols` | **16/16** libraries resolve every symbol -- the check that owns new TU boundaries (a `.so` may carry an undefined symbol, so `all` going green is not evidence) |
| gate **47** `gate-optional-build` | PASS on the cumulative optional tree `fb76b562` (measured with the r509 review) |
| FA op matrix / census / text | `test-backend-ops -o FLASH_ATTN_EXT` **7763/7763**, the `GGML_CUDA_FA_STAGE_PROBE` dispatch census byte-identical, greedy text `sha=ad1333a99867` unchanged from r507 (measured on the shipped trees in 261213.014/.016) |

**Why these and not the whole catalogue.**  `AGENTS.md` -> *Pick the gate*: a changed patch artifact owes
`validate-set` + the rung reconciliation; a change to the FA policy layer's *placement* owes the FA gates (the op
matrix, the prefill KLD, the speculator purity arm, the shlib check) with a census proving the moved path still
served the op.  No arithmetic, dispatch table, instance set or knob moved, so nothing else is owed -- and the two
gates the tree had been owing since r508 are now paid.

**Release actions.**  Delivery commit + annotated tag `v19-8e821c729-r509`; `scripts/fork-refresh.sh --push` re-cuts
the personal fork's `rdna-boosts` branch at `.base` and pushes it (target `git@github.com:stew675/llama.cpp.git`,
`--force-with-lease` only), with the re-cut tip **`54f58c195`** = `release.json.tip`; the CI validate workflow runs
from the tag.  The container images are built off-host by the worker watcher (`radiance`), which polls for the new
tag and runs that tag's `scripts/build-containers.sh --push --prune` there -- this release is a **first build of a
new tree**, so it is a full rebuild of every TU on the worker, not the ~10 min incremental case.  The resolution
check afterwards is `scripts/build-containers.sh --verify-only`, run on the primary box once the worker has
published (never the image build itself: it pins every core and would contaminate any timing arm).

**What this release does NOT carry.**  `S3`/`S4` (the kernel/launcher TU split) were not taken -- the maintainer's
`D2` -- so `launch_fattn` keeps upstream's signature and the 171 instance TUs keep instantiating the launcher; a
kernel-shape edit still costs the set, by design.  `TODO` #473 (the per-TU device codegen cost) is untouched and is
the next session's own axis.

## 261213.017 -- the `fa-tu-decoupling` campaign CLOSES at `S2` and moves WHOLE to `archive/work/`: `S3`/`S4` were not taken, so the FA policy split ships as it is and the seam register stays empty

The maintainer's decision: the campaign's own exit criterion (`REBASE.md` §R6 -- a policy edit at <= 8 objects) is
met by what r508/r509 already ship, so **`D2` is not taken and `S3`/`S4` (the kernel/launcher TU split for the tile
and MMA families) is not done**.  That is not a refutation and nothing in it is owed: `launch_fattn` keeps upstream's
signature, the 171 instance TUs keep instantiating the launcher per pair, and a kernel-shape edit therefore still
costs the set -- which is the delivery's feature (native typed reads), not a defect this campaign was asked to fix.

**What shipped and stays shipped.**  `S1` (r508) put the FA runtime policy in its own TU and `S2` (r509) moved the
delivery's 14 narrow `common.cuh` helpers into cone-sized headers; both are pure code moves and both are in
`patches/`.  A policy **body** edit is now **1 object / 1.3 s** (was 178 objects / 4 m 54 s) and an edit to a moved
`common.cuh` helper **14 objects / 1 m 32 s** (was 318, i.e. the whole backend).  Neither step touched a file the
delivery does not own: `SEAMS.tsv` is still **empty**, where the design predicted four `include` rows, and the
optional `0101` was re-cut with `S1` and is in `optional/mixed-kv/`.

**The move.**  `wip/fa-tu-decoupling/` -> `archive/work/fa-tu-decoupling/` (`git mv`, so the record's history
follows it), its `README.md` opened with a CLOSED header naming the decision and what was not taken, and
`wip/CAMPAIGNS.md` lost the campaign's table row and had its OPEN note replaced by an ARCHIVED one.  No stub is left
behind.  **Live pointers moved with it** -- `INVARIANTS.md` r508/r509, the four `patches/README.md` notes and
`optional/mixed-kv/README.md` now name `archive/work/fa-tu-decoupling/`, and the campaign's own prose (`HANDOVER.md`,
`PATCHES.md`, `REBASE.md`, `prototype/README.md`) names the new path in the commands it hands a future session.
**What was deliberately NOT touched:** the shipped artifacts that mention the old path inside a source comment
(`patches/0000-*.patch`, `rdna-boosts-all.patch`, `optional/mixed-kv/0101-mixed-kv.patch`) -- a comment edit is a
tree change and a new sha256 for no gain -- and the campaign's **tools** (`tools/split-policy.py`,
`split-common.py`, the `prototype*/` files), because the embedded comment text is what `--self-test` compares
byte-for-byte against the measured prototype; both self-tests still read BYTE-identical after the move.  Dated
records that name the old `wip/` path (`WORKLOG.md` 261213.014/.015/.016, `archive/worklog/WORKLOG-20261212.md`) are
historical locations and stand as written.

This is a docs-only change: no patch artifact, `release.json` or optional artifact moved, so no gate is owed
(`AGENTS.md` -> Verify).

## 261213.016 (r509) -- S2 of `fa-tu-decoupling` folded: the delivery's narrow `common.cuh` additions move into cone-sized headers (318 -> 14 objects), with the block chain re-cut the same way as S1

`common.cuh` is upstream's catch-all and **318 objects include it**, so an edit to any delivery addition in it
rebuilt the whole backend.  S2 moves the additions whose caller cone is *narrow* into two delivery headers and
adds one `#include` to their call sites, which is 17 files in total.

**The census decided the seam, not a guess.**  Inverting the build's `depend.make` (object -> header) gives each
candidate its object fan-out: of the delivery's additions, **14 functions have a cone of 1-13 objects** and are
moved; three stay although they look movable (`ggml_cuda_is_copy_stream_index`, `ggml_cuda_slab_stats_on`,
`ggml_cuda_xor_lane`) because **`common.cuh` itself calls them**, and moving one would force `common.cuh` to
include the new header and put all 318 objects back in the cone; four more stay because their cone is most of the
backend already (`fattn_stage_max_bytes` 180, `grid_stall_pad` 185, `mad` 195, `shfl_xor` ~everything), where a
move buys 318 -> ~180 for another wide header.  Struct/field additions are out of scope (parked, `DESIGN.md`
F4).

| header | contents | an edit rebuilds |
|---|---|---:|
| `ggml-cuda/common-rdna-host.cuh` | 11 host helpers (11 call-site files) | **14 objects** |
| `ggml-cuda/common-rdna-dev.cuh` | 3 device helpers (2 tile headers + `unary.cu`) | **10 objects** |
| `ggml-cuda/common.cuh` | everything else, unchanged | 318 |

**Measured on the shipped tree:** a one-line edit in a moved function (`GGML_CUDA_BF16_SRC1_CACHE`'s default)
rebuilds **14 objects in 1 m 32 s** where it was 318 objects / the whole backend; the revert is 0.5 s.  This is
the campaign's "315 -> tens" prediction, realised.  Same-seed greedy text identical (`sha=ad1333a99867`),
`check-shlib-symbols.sh` green, and `git diff` against r508 is exactly **17 include lines + 219 moved lines** --
nothing else in the tree moved.

**The re-cut, and why it is reproducible.**  Six blocks carry the change (`0000`, `0001`, `0003`, `0011` add the
definitions; `0000`, `0001`, `0006`, `0007` carry the include lines of the files they first touch), so the move
is replayed at every rung, not applied at the tip: `wip/fa-tu-decoupling/tools/split-common.py` extracts the 14
units from a rung's `common.cuh` (brace **and** preprocessor-depth aware -- a brace-only scan splits `#if`
regions, and a rung legitimately holds a *partial* function, which it refuses to move), and
`tools/recut-s2.py` drives it per patch with two trees (the patches still apply to the untransformed chain) and
verifies the applied tip byte-equal.  Two mistakes are recorded in the tools as guards because they cost a cycle
each: feeding a re-cut tool its own output, and initialising the "before" state to the transformed fork point
(which silently drops every include line).

**Gates.**  `validate-set.sh` **OK** (strict apply on a fresh tarball, the optional artifacts on the default
tree, the cumulative optional order, Windows portability, credit, rung reconciliation, system headers, tree
hygiene, block closure); gate 38 **OK** with 9 decision rows (the S1 four plus five for the minimal-diff
normalisation, each naming the `git diff` verification); block syntax **76**, at the ratchet -- the first S2
attempt read 77 because a partial rung had moved a dangling `{` into the new header, which is exactly the class
that ratchet exists for; gate 47 **PASS** on the cumulative optional tree `fb76c562`; `test-backend-ops` and the
FA text/census arms unchanged (pure move).  Deliverable: default tree `ecf6d15c`, tip `54f58c195`, optional tree
`fb76c562`.  No tag, no fork refresh, no container image.

## 261213.015 (r508) -- S1 of `fa-tu-decoupling` FOLDED: the FA runtime policy lives in its own translation unit, the block chain is re-cut, and the optional `0101` is re-cut with it

The campaign's `S1` is a delivery change now.  `patches/` was re-cut (blocks `0000`, `0001`, `0004`, `0012`,
`0016` -- every block that added lines to `fattn-rdna.cuh`), regenerated `release.json` (`v19-8e821c729-r507`
tree `72e806ff` -> **tree `cc17c612cd0546db8442a0dd13f7b5fc5978d5dc`, tip `23bf92d99`**, `n_blocks` 19 /
`n_default` 20 / `n_optional` 2 unchanged), and `rdna-boosts-all.patch` regenerated from the new tree.

**What the split is.**  `ggml-cuda/fattn-rdna.cuh` (100 % delivery-created, 685 lines) held two different
things: the **kernel shape** an FA instance TU reads at compile time, and the **runtime policy** the launcher
asks.  It is now three files: `fattn-rdna.cuh` = the kernel-shape half only (69 lines: `GGML_CUDA_FA_Q8_CHUNK`,
`enum fattn_kv_native_type`, `FATTN_KV_NATIVE_PER_OPERAND`, the `constexpr`
`ggml_cuda_fattn_native_type_from_kernel<>`), `fattn-rdna-policy.cuh` = 10 declarations, `fattn-rdna-policy.cu`
= the bodies, moved verbatim (578 of the 583 removed lines reappear byte-identical; the other 5 are two comments
the move made wrong).  Measured on the **shipped** tree: a policy **body** edit rebuilds **1 object / 1.3 s**
(2 objects / 2.6 s for `llama-cli`, which includes the `.so` link) where the r507 tree paid **178 objects /
4 m 54 s / 111 m 34 s CPU** for the same one-integer edit.  Cold build unchanged, as the campaign predicted.
The invariant is `INVARIANTS.md` r508: a policy body must not live in a header an instance TU includes, and the
matrix (`wip/fa-tu-decoupling/tools/rebuild-matrix.sh`) is the detector at every re-cut.

**Corrected by measurement, and that correction is the campaign's real finding.**  The design in `DESIGN.md` §F4
said "split the header into a constexpr half plus a policy header" and predicted 178 -> ~4.  That shape measures
**178 -> 178**: `_tile_case<>` and the MMA case are templates defined in `fattn-tile.cuh` / `fattn-mma-f16.cuh`
and every instance TU *explicitly instantiates* them, so the launcher -- and therefore any inline body it calls --
is in the cone wherever the header lives.  The bodies must move to a **translation unit**.  `DESIGN.md` §F4, the
ladder table and `README.md` now carry the correction and its number.

**How the re-cut was made reproducible.**  A block is a LAYER, so the move had to be replayed at every rung that
touches the header, not applied once at the tip (`AGENTS.md`: no per-build requirement on an intermediate rung
since r332, so a rung need only APPLY).  Two instruments, both kept:
`wip/fa-tu-decoupling/tools/split-policy.py` (segments a `fattn-rdna.cuh` state into the three files, with
`--self-test` proving it reproduces the measured prototype **byte-for-byte**) and `tools/recut-s1.py` (drives it
per patch and verifies the applied tip is byte-equal to the prototype).  The re-cut's residue is 4 `moved, not
retired` decision rows in `patches/FILE-SET-RETIREMENTS.tsv`; block-syntax residue is unchanged at the ratchet
(76).

**The optional `0101` is re-cut in the same change** (the maintainer's definition of done): its four policy hunks
move into `fattn-rdna-policy.cu`, two declarations land in `fattn-rdna-policy.cuh`, and
`ggml_cuda_fattn_tile_kv_mixed_ok` becomes one **exported** definition -- it was `static inline`, and
`fattn-tile.cu` + `fattn.cu` call it from their own TUs, so without that the artifact does not link (a BUILD
failure, not an apply failure; gate 47's reason to exist).  Nine of its ten files are byte-identical to the r507
cut.  `optional/mixed-kv/README.md` gained an `r508` entry plus a "Where the code lives" paragraph, and its
sha256/producing-tree records were re-derived.

**Gates, all on the shipped tree or the trees it derives.**  `validate-set.sh` **OK** (checksums, fresh-tarball
strict apply, optional artifacts on the default tree, the cumulative optional order, Windows portability, credit,
rung reconciliation, system headers, tree hygiene, block closure, block syntax).  Gate 38 (`check-rung-file-sets`)
**OK**, 4 explained / 0 unexplained.  Gate 47 (`gate-optional-build.sh`) **PASS** on cumulative tree
`fbe320b204b7c2f177a7568e760b24df31fb97a0` (all target, 16 libraries resolve).  `gate-mixed-kv.sh` **12/12** on
that build (FLASH_ATTN_EXT 7750/7750 default, 7734/7734 mixed0, 7734/7734 native0, width purity for all three
pairs, three text arms, both refusals, journal clean).  `test-backend-ops -o FLASH_ATTN_EXT` **7763/7763** on the
default build; same-seed greedy text `sha=ad1333a99867` (identical to r507); the `GGML_CUDA_FA_STAGE_PROBE`
dispatch census byte-identical; `check-shlib-symbols.sh` green on both builds.

**Not done here:** no tag, no fork refresh, no container image.  The local `rdna-boosts` branch in `~/llama.cpp`
was re-cut from `patches/` (deterministic: tip `23bf92d99`) so the checkout matches the delivery; the fork's
branch and the release tag are the maintainer's to cut.  Campaign record: `wip/fa-tu-decoupling/`
(`MEASUREMENTS.md` §M7.6, `DESIGN.md` §F4, `OPTIONAL-INTERACTION.md`, `tools/`, `prototype/`).

## 261213.014 (wip: `fa-tu-decoupling`, S0+S1; NO delivery artifact changed) -- the FA policy layer moves into its own translation unit: a one-line policy edit goes 178 objects / 4 m 54 s -> 1 object / 1.3 s

The campaign that was seeded 2026-12-12 to stop FA *policy* edits forcing a whole-FlashAttention rebuild has its
first two rungs measured.  Nothing is in `patches/`, `optional/` or a block, no `TODO` item was created, and
`~/llama.cpp` was left clean on `rdna-boosts` at the release tip (`build-rocm` rebuilt to match); the two
prototypes are patches under `wip/fa-tu-decoupling/prototype/` and were applied only to a scratch branch.

**S0 (the baseline), on the r507 tree / `build-rocm` / gfx1201.**  `tools/rebuild-matrix.sh` reproduces the
campaign's matrix (`fattn-rdna.cuh` 178 objects of which 171 are FA instance TUs, `fattn.cuh` likewise at 26
lines, `common.cuh` 317, `fattn.cu` 1).  The wall-clock baseline the complaint is actually about: a **one-integer
policy edit** (`GGML_HIP_FA_BAND_H256_MIN_WORK` 20000 -> 20001) costs **4 m 54 s wall / 111 m 34 s CPU** on
`--target ggml-hip -j 24` **with ccache on**, because all 171 instance TUs really do re-preprocess.  The control
that makes the number mean something: a `touch` with *unchanged* content on the same header is **1.6 s** (all
ccache hits).  ccache already covers a touch; it cannot cover an edit.

**S1, CORRECTED BY MEASUREMENT.**  The campaign's `S1` as designed (split `fattn-rdna.cuh` into a constexpr half
plus a second header of the runtime half, add four `#include`s) does **not** reach its own oracle, and the reason
is worth carrying forward: `_tile_case<>` and the MMA case are templates defined in `fattn-tile.cuh` /
`fattn-mma-f16.cuh`, and **every instance TU explicitly instantiates them** (`DECL_FATTN_*_CASE`).  The launcher
is inside the instance TU's cone wherever its header lives, so *inline bodies* stay in the cone too.  The shape
that works is one step further: the policy becomes an **API (10 declarations) plus one translation unit**.
Built that way: `fattn-rdna.cuh` keeps only the kernel-shape half (685 -> 69 lines: the staged-chunk width, the
`fattn_kv_native_type` codes and the `constexpr` per-instantiation mapping), `fattn-rdna-policy.cuh` declares, and
`fattn-rdna-policy.cu` holds the bodies **moved verbatim** (578 of the 583 removed lines reappear byte-identical;
the other 5 are two comments the move made wrong).  Measured: **a policy body edit is now 1 object, 1.3 s**; an
API edit or a kernel-shape edit still costs the set (that is `S3`/`S4`'s territory, still the maintainer's `D2`).
Cold-build cost unchanged (111 m 37 s against 111 m 34 s of CPU -- the bodies are a negligible part of a 120 s
tile TU), which is what the design predicted and what makes this a *development-speed* win and not a build win.
**`S1` has ZERO upstream seams** -- the include lands in `fattn-rdna.cuh`, which the delivery owns, so the four
`include` rows `SEAMS.tsv` expected never appear and the campaign's own re-base cost metric stays at zero.

Evidence for a code *move* rather than a change: same-seed greedy text identical (`sha=ad1333a99867`,
Qwen3.8-27B Q4_K_XL, `-ctk q8_0 -ctv q8_0`); the existing `GGML_CUDA_FA_STAGE_PROBE` dispatch census
**byte-identical** before/after on both the default arm (80 `TILE` + 32 `MMA_F16`, `natK=1 natV=1`) and the
band-forced arm (`GGML_HIP_FA_BAND_WMMA_H256=1`); `test-backend-ops -o FLASH_ATTN_EXT` **7763/7763**;
`scripts/check-shlib-symbols.sh` green on all 16 libraries (the new TU boundaries are that check's class).

**The optional block `0101` IS affected**, as suspected: 5 of its hunks are `fattn-rdna.cuh` policy and 9 of its
10 files are untouched, so the re-cut is mechanical -- and it was done and **builds**, as
`wip/fa-tu-decoupling/prototype/0101-mixed-kv-onsplit.patch` (+198/-11).  It surfaces one real linkage change the
shipped artifact hid behind `static inline`: `ggml_cuda_fattn_tile_kv_mixed_ok` is called from `fattn-tile.cu`
*and* `fattn.cu`, so it must be exported once it has one definition.  `0100` (two-lane prefill) is untouched.
The upside for `0101` is that its whole policy delta becomes a 1-object edit.  Its runtime gates
(`gate-mixed-kv.sh`, `gate-optional-build.sh`, `validate-set.sh`) are owed when it becomes a delivery change.

**Also measured, no work done:** `S2`'s call-site census (`common.cuh`, the design's own precondition for the
step) -- the delivery adds **52** `static inline` functions there with **98** call edges and a widest fan-out of
**8** files, so `S2` is viable but per-function modest (~315 objects down to tens) and is not a wash.
Record: `wip/fa-tu-decoupling/` (`MEASUREMENTS.md` §M7/M8, `OPTIONAL-INTERACTION.md`,
`prototype/README.md`); no other file changed and no gate is owed for wip prose.

## 261213.013 (r507) -- issue #494 answered and relabelled, and the campaign record archived (`archive/work/moe-cache-translation/`)

The reply was posted from the campaign's draft (`gh issue comment 494`, comment 7676621469): the two caches and why the
report aborted, what `--moe-cache-mib` / `--moe-cache-cpu-share` mean now, the corrected configuration for the reporter's
box, and that it lands in r507.  No em dashes or en dashes in the posted body (checked before posting).  One correction
was made to the draft first: it said a total below 6144 MiB is refused on three cards, which is only true for an EQUAL
split -- the shipped refusal prints each device's share and the minimum for the actual split, so the sentence now says
that.  Labels: `not-a-bug` removed, `fixed` added (`documentation`/`discussion` kept).  The issue is left OPEN for the
reporter to confirm; closing it is not an agent's call.

The campaign record moved `wip/moe-cache-translation/` -> `archive/work/moe-cache-translation/` (promoted, not stubbed),
its `wip/CAMPAIGNS.md` row was removed, and the paths the live record cites (`INVARIANTS.md` r506-wip/r507, the previous
day's entries) were corrected to the archive location.  `wip/` no longer claims any in-flight work on this.

## 261213.012 (r507) -- the release: tag `v19-8e821c729-r507`, the gate ladder on tree `72e806ff`, the fork re-cut (tip `8ab18c02b`), and the campaign closed with issue #494 answered

**Nothing outstanding: this is the cut that lands 261213.011.**  Blocks `0000` + `0012` + `0014` + `0017` were amended in
the working chain and both optional artifacts re-cut against the new default tree; `release.json` is derived, not typed.

**The set.** 19 official + 1 temporary = 20 default patches, plus the re-cut `optional/0100` + `0101`.  `release.json`:
base `8e821c729` (base tree `746e9b3cf3`), **tip `8ab18c02b`**, **tree `72e806ffdd82cd89377c7fd353ce7133a012ffde`**,
optional trees `38069d24f` / `33859d605` alone and `2007441a3` cumulative.  The tip and tree are DERIVED
(`make-release.sh` adds a worktree at `.base` and runs `apply-all.sh`), and the derivation agrees with an independent
canonical apply in `~/llama-canonical-r507` run from the same patches -- one tree, three ways.

**Blocks touched** (a note each in `patches/README.md`, the amendment entry `261213.011` there): `0017` the two option
handlers + the regenerated `tools/*/README.md` (folded into `0018`, the last official block that touches `arg.cpp` --
the plan's `0017` predates that block's three scan options); `0012` the arena's total -> per-device division, the floor
refusal and the per-device budget; `0014` the `--fit` reserve that must reserve the same share (`common_fit_cache_reserve`
is that block's code, so the mirror cannot live in `0012` without a forward reference); `0000` the used-expert readback's
`id < 0` tolerance with its census, bisect arm and fault injector.

**The ladder, on tree `72e806ff`** (recorded with `scripts/gate-evidence.sh`; every row is a PASS on that tree):

| gate | result |
|---|---|
| gate **68** `gate-moe-cache-cli` | **PASS 31/31**; `control-neg` (the PRE-FIX build on the reporter's shape) FAILS as required -- exit 134, `ggml-backend.cpp`'s readback assert.  1 device `6000 -> 6000 MiB`; 3 devices `-sm layer` `12288 -> 4277 / 4277 / 3733` (each census budget equal to its share, sum 12287 = floor division); 2 devices `-sm tensor` `8192 -> 4096 / 4096`; refusal `1024 MiB over 1 device(s) ... at least 2048 MiB` |
| `check-gen-docs` | green on the working tree (regenerated in `0018`) |
| `validate-set` | checksums, fresh-tarball strict apply, both optional artifacts alone and cumulative (`2007441a3`), Windows portability scan |
| `check-rung-file-sets.py` | 22 -> 22 blocks, 1437 -> 1437 files, 241 -> 241 defines, 654 -> 658 envs (the four new ones), 18 -> 18 options; **0 loss / 0 gone / 0 shrunk** |
| gate **47** `gate-optional-build` | cumulative optional tree builds and links (`all` profile) |
| gate **49** `check-offline-tests` | CPU-only ctest green; the four environment-exempt tests reported, not dropped; `test-arg-parser` + `test-llama-context` pass |
| `check-shlib-symbols` | 16 shared libraries resolve every symbol |
| `gate-host-pool` | 13 arms + the tensor-split pair, one text per arm group |
| `gate-prefill-logits` | base recorded from the **pre-r507 r506 build**, candidate **KLD 0.000000 / 100.000 %** -- the default path is bit-identical |
| `gate-moe-residency-repro` | 8 fresh processes at `MOE_EXPERT_CACHE_MIB=8192` read one text (`86b796d314e3`), the 12288 pressure and `--spec-type none` controls agree, the census churned (8985 evictions), acceptance 0.68836 |
| coherence | `110 chars sha=461ca8cd0e88` on every arm and on the pre-fix build |

**Why these and not the whole catalogue.** `AGENTS.md` -> *Pick the gate* names them for this change: an option's
semantics + `arg.cpp` (gen-docs, gate 49), the arena's sizing (residency selects the kernel set -> the repro gate, and
prefill-logits on the default path), the scheduler's staged-input readback (host pool), a re-cut artifact
(`validate-set`, rung reconciliation), and the optional artifacts it re-cuts (gate 47).  The pre-fix binary preserved at
`~/.cache/rdna-boosts/pre-fix-r506/` is what makes gate 68's negative control reproducible.

**Release actions.**  Delivery commit + annotated tag `v19-8e821c729-r507`; `scripts/fork-refresh.sh --push` re-cuts the
personal fork's `rdna-boosts` branch at `.base` and pushes it (target `git@github.com:stew675/llama.cpp.git`,
`--force-with-lease`); the CI validate workflow runs from the tag.  The container images are built off-host by the worker
watcher (`radiance`) from the tag; `scripts/build-containers.sh --verify-only` is the resolution check afterwards, and it
is **not** run on the primary box.

**Campaign closed.**  `wip/moe-cache-translation/` (the seven documents) moves to
`archive/work/moe-cache-translation/` -- promoted, not stubbed, per the no-stub rule -- with the `wip/CAMPAIGNS.md` row
removed and every path in the record corrected.  The reply on issue #494 is posted from `ISSUE-494-REPLY.md` (archived
with the campaign) and the `not-a-bug` label revisited, per the maintainer's decision of 2026-12-13.

## 261213.011 (code landed on the working chain; the re-cut is PENDING the maintainer's approval) -- `moe-cache-translation` implemented: upstream's two MoE-cache options are translated onto the delivery's arena, the readback tolerates a negative id, and the new gate fails on the pre-fix build

**Blocks `0017` + `0012` + `0000` amended in `~/llama.cpp`'s working chain (three files of code, one of them a generated
docs regeneration); nothing is in `patches/` yet, and no tag, no push, no `TODO` handle.**  Gate 68
(`scripts/gate-moe-cache-cli.sh`, new, delivery-level) **PASS 31/31** on the fixed tree and the pre-fix binary **FAILS**
its `control-neg` arm.  The gate and its evidence are delivery-level, so they land with the cut; the three blocks' code
lands in the re-cut that follows this entry.

**What was implemented (the decided surface from 261213.010, not a re-decision).**

1. **`0017` (`common/arg.cpp`)** -- `--moe-cache-mib` no longer sets `params.moe_cache_size` (the only construction gate
   upstream's `llama_moe_cache` had, so it is dormant from every delivery run now); it publishes the value as
   `MOE_EXPERT_CACHE_MIB_TOTAL` and `0` disables the cache.  `--moe-cache-cpu-share` forces the value to `0` and warns
   above `0`, naming `GGML_OP_OFFLOAD_MIN_BATCH` and printing its CURRENT value.  Both notices are `fprintf(stderr)`
   -- see finding 1 below -- and both help texts are rewritten; the generated `tools/{cli,completion,server}/README.md`
   are regenerated.
2. **`0012` (`ggml/src/ggml-cuda/moe-expert-cache.cu` + `common/fit.cpp`)** -- a third budget input: the total is divided
   across the devices that hold host-resident expert bytes in proportion to those bytes (`resolve_total_locked`, called
   from `alloc_all_locked`), the below-2048-MiB case ABORTS with the arithmetic and the minimum total, every device is
   then sized against its own share, and `--fit` reserves the same share and names its source.  An APU's GTT store
   replaces a total with the store's extent (one WARN), and a non-numeric total is reported and reads as `0`.
3. **`0000` (`ggml/src/ggml-backend.cpp`)** -- the used-expert readback SKIPS `id < 0` (an expert this arm does not own
   cannot be staged), keeps the upper bound as an assert, counts the skips per table at `-lv 4`, and stages nothing when
   a pass's ids are ALL negative; `GGML_SCHED_IDS_NEGATIVE=0` restores the assert (bisect arm) and
   `GGML_SCHED_IDS_NEGATIVE_INJECT=N` feeds synthetic negative ids through the same test (diagnostic).

**Measured** (gfx1201; Qwen3.6-35B-A3B UD-Q4_K_M, `--cpu-moe --load-mode none`, model and box as in the campaign).  The
division: one device `6000 MiB total -> 6000 MiB` (arena 3936.5 MiB, 54 slots/table, a partial arena as asked); three
devices `-sm layer` `12288 -> 4277 / 4277 / 3733 MiB` (42/42/36 tables, sum 12287, floor division) with each device's
census budget EQUAL to its share; two devices `-sm tensor` `8192 -> 4096 / 4096 MiB` (so the weighting map IS populated
per real device behind the Meta split -- the handover's verification point, and no "devices that own routed ops"
fallback was needed).  The refusal: `--moe-cache-mib 1024` on one device aborts at `resolve_total_locked` with
`1024 MiB over 1 device(s) gives device 0: 1024 MiB (100.0 % of the host experts) -- below the 2048 MiB/device ...
at least 2048 MiB`.  Precedence: `MOE_EXPERT_CACHE_MIB=4096 --moe-cache-mib 9000` sizes the arena at 4096 and prints both
notices.  Text: **every arm reads `110 chars sha=461ca8cd0e88`**, which is the pre-fix build's own default hash (measured
on both binaries), and `--moe-cache-mib 0` reads it too.  The negative control: the PRE-FIX binary on the reporter's shape
(`MOE_EXPERT_CACHE_MIB=0 --moe-cache-mib 1024 --moe-cache-cpu-share 1.0`) exits 134 at
`ggml-backend.cpp: GGML_ASSERT(id >= 0 && id < n_expert) failed`, and the same shape on the fixed build runs and reads the
default text.

**The gate** (`scripts/gate-moe-cache-cli.sh`, gate **68**, 31 criteria): section A grades the parse-time notices with a
model-free `-h` run (including that the share notice follows `GGML_OP_OFFLOAD_MIN_BATCH`, asserted at 32 and at 64 through
the env, so a hardcoded number fails); B the 1-device arms (`default`, `mib`, `mib-env`, `mib0`, `mib-both`, `share0`,
`share1`); C the 3-device `-sm layer` division (proportional, sum, floor, census agreement, text against the same shape
without the option); D the 2-device `-sm tensor` division; E the readback (skip counted, text unchanged, the bisect arm
MUST abort, the unparseable total reported); F the pre-fix control, which MUST fail.  A build whose `default` arm prints
no census is the pre-change binary and SKIPs; a missing `PREFIX_BIN` SKIPs rather than passing vacuously.

**Findings reported before this work landed, and what was done with each** (none of them changes the decided surface):

1. **The handover's premise about parse-time WARNs is wrong in this tree.**  It said `llama-cli` applies the ERROR
   threshold only at the END of arg parsing, so a handler's WARN would be visible.  The code applies
   `params.verbosity` at the START of `common_params_parse_ex` (`common/arg.cpp:792`) and `llama-cli` sets
   `LOG_LEVEL_ERROR` before parsing (`tools/cli/cli.cpp:36`), so the handler's `LOG_WRN` is filtered; measured three ways
   (see `INVARIANTS.md` r507 item 1).  Fixed in the mechanism only: the notices use the parse loop's own bare
   `fprintf(stderr, "warn: ...")` channel, which is the in-tree form for a notice about the command line, so the decided
   behaviour (a WARN at parse time, visible by default) is what shipped.
2. **The total cannot travel in a `common_params` field alone, and no field was added.**  `common_fit_params()` never sees
   `common_params`, the model-load preflight runs before `common` knows anything, and block closure forbids `0012`/`0014`
   reading a field added by `0017`.  The env var (`MOE_EXPERT_CACHE_MIB_TOTAL`, documented in `ENVIRONMENT.md` §1.2 as a
   real knob) is the one channel all three see; it also gives an env-only user the upstream semantics directly.  A
   `common_params` field with no reader would have been dead code, so none was added.
3. **The generated docs belong to `0018`, not `0017`.**  The plan's reason ("block `0017` is the last official block
   touching `common/arg.cpp`") is stale: `0018` adds `--model-scan` / `--chat-template-scan` / `--chat-template-trust`
   there.  The substance (regenerate, fold into the last official block that touches `arg.cpp`, never `0300`) holds;
   `scripts/check-gen-docs.sh` is green on the working tree.
4. **The `-1` fix needed one more guard than the plan listed.**  After the skip, an all-negative pass leaves the
   used-expert bitset empty and the next statement scans for the first set bit -- an out-of-bounds read plus a bogus
   `copy_experts`.  "Stages nothing" is now an explicit early return (and the pre-fix binary never got that far, because
   the assert fired first).
5. **The tolerant half is unreachable from a delivery run once the engine is dormant**, so a gate arm that merely runs the
   reporter's shape would prove nothing about it.  Two things were added for that: the fault injector
   (`GGML_SCHED_IDS_NEGATIVE_INJECT`, with the bisect arm aborting on the injected id -- the in-fix non-vacuity control)
   and the pre-fix `control-neg` arm (the class-level one).  No `TODO` item, no new block, and no change to
   `tests/test-llama-archs.cpp` (its MoE-cache row sets no CPU share, and with the arena on upstream's CPU arm is not
   built at all, so a row there would not reach the class).

`ENVIRONMENT.md` §1.2 (both option rows rewritten, `MOE_EXPERT_CACHE_MIB_TOTAL` added) and §2 (`GGML_OP_OFFLOAD_MIN_BATCH`
documented as the delivery's real CPU/GPU cut), `DIAGNOSTIC.md` §2 (`GGML_SCHED_IDS_NEGATIVE` + its injector, and the
`GGML_MOE_HOST_OFFLOAD` row corrected: it no longer gates anything about upstream's CPU arm), `patches/README.md` (the
261213.011 amendment + a note on each of `0000`/`0012`/`0017`), `README.md` and `COMMUNITY-CONFIG.md` (the arena is THE
cache, the upstream options are its spellings), `MANIFESTS.md` (gate 68 with its evidence), `scripts/README.md`,
`AGENTS.md` (the pick-the-gate row + the scripts index), `INVARIANTS.md` r507, `CONTRIBUTORS.md` (`@geekyjackson`,
`register`: their report is the gate's negative control).

**Still owed for the release** (the maintainer's approval first, then): the three block amendments through
`apply-all.sh`/`make-patches.sh` from a canonical chain at `release.json.base`, `make-release.sh` (derived `.tip`/`.tree`),
`check-rung-file-sets.py` per rung and on the whole set, `validate-set.sh`, `check-gen-docs.sh`, `check-offline-tests.sh`
(a runtime policy replaces upstream's; `test-arg-parser` must stay green), gate 47 (`gate-optional-build.sh` -- block
`0012` is an optional artifact's base), `check-shlib-symbols.sh`, `gate-host-pool.sh`, `gate-prefill-logits.sh` on the
host-expert shape, `gate-moe-residency-repro.sh` (a budget change selects the kernel set) and the coherence arms; then
the fork refresh, and only then the #494 reply (whose draft says the minimum is "6144 MiB on three cards" -- with a
proportional division it is whatever the message prints for that split, so that line was corrected in the draft).

## 261213.010 (no delivery revision) -- `moe-cache-translation` P0 is DECIDED: the delivery's cache is the only supported engine, upstream's goes dormant with no CLI path, and its two options become a translation plus two warnings

**Campaign records only.  Nothing in `patches/`, no code landed, no block cut, no `TODO` handle.  Docs only, so no
delivery gate is owed.**

The maintainer has decided the surface, which is what P0 was blocking on since 2026-12-12.  The substance, recorded in
`PLAN.md` P0:

1. **This delivery's MoE cache is the only supported engine.**  It predates upstream's and is the part of the delivery
   that is validated here, so when these patches are applied upstream's `llama_moe_cache` must be **dormant at all
   times**, i.e. no viable run-time path to it.  It stays compiled and present (the C API keeps it driven, so it is
   dormant rather than dead code), and a run of both is not a supported mode.
2. **`--moe-cache-mib N` is translated, not refused**: it sizes this delivery's cache as a **total**, divided across the
   devices that actually hold host experts **in proportion to the split** (not equally, and not by every device), with a
   WARN saying which cache it now sizes.  Minimum 2048 MiB/device, so a total that would fall below that is refused with
   the arithmetic and the minimum printed.  `0` means the cache disabled, as it does upstream.  An explicit
   `MOE_EXPERT_CACHE_MIB` (per device) wins, with a WARN that the environment overrode the command line.
3. **`--moe-cache-cpu-share F` is accepted and ignored**, WARNed for any value above `0`, naming
   `GGML_OP_OFFLOAD_MIN_BATCH` and printing its current value, because that workload-size cut is this delivery's real
   CPU/GPU decision and the per-expert share has no analogue here.
4. **`GGML_OP_OFFLOAD_MIN_BATCH` therefore gets a documented row** (`ENVIRONMENT.md` §2, cross-referenced from
   `DIAGNOSTIC.md` §2) -- the delivery now points users at it, and AGENTS rule 9 applies.
5. **No `TODO` handle**, because the campaign's definition of done is *no outstanding item*: anything that would need one
   is fixed here or is not owed.
6. **The 14x attribution is dropped with the state it described.**  It was owed only for the both-engines-on run, which
   dormancy removes from the command line.  Recording that explicitly so a later session does not re-open it.
7. **Issue #494 is answered after the campaign completes**, with the policy and the compatibility direction and no em
   dashes.  The draft is `archive/work/moe-cache-translation/ISSUE-494-REPLY.md`; it is **not posted yet**.

The implementation is one change across three blocks, written out as `PLAN.md` P0's step list: `0017` (`arg.cpp`: stop
setting `moe_cache_size`, record the total, both WARNs, regenerate `tools/*/README.md`), `0012` (the arena's sizing path:
the split-proportional total, the floor abort, the translation line, and `common/fit.cpp` kept in step), `0000` (the
`id < 0` readback defence, which the C-API path still needs), then `scripts/gate-moe-cache-cli.sh` with its pre-fix
negative control, the docs, and the cut.  Nothing is cut yet; block amendments are the maintainer's call.

**Two mechanical findings from this round, both folded into the plan**: `llama-cli` runs at `LOG_LEVEL_ERROR`
(`tools/cli/cli.cpp:36`) and applies it only at the end of arg parsing (`common/arg.cpp:792`), so the translation WARN
must be emitted **at parse time** to be seen in a default `llama-cli` run, with the per-device numbers on a separate
`-lv 4` line; and the total cannot be divided in `arg.cpp` at all, because the device list does not exist until
`llama_model_moe_cache_preflight` (`common/common.cpp:1630`), which `common/fit.cpp` mirrors.

---

## 261213.009 (no delivery revision) -- `moe-cache-translation` P1b: upstream's MoE cache works here ONLY with the delivery's arena off, and with both on the delivery pays for its cache and gets none of the reads (3-14x)

**Measurement and campaign records only.  Nothing in `patches/`, no block proposed, no code landed, no `TODO` handle.
Docs-only, so no delivery gate is owed.**

The maintainer's question after P1 was the right one: before choosing a surface, establish what is even *possible* --
is upstream's `llama_moe_cache` functional with the delivery applied, what decides which cache serves, and does turning
it on break what the delivery provides.  Measured on the r506 build and recorded in the campaign's new
`COEXISTENCE.md`; Qwen3.6-35B-A3B UD-Q4_K_M, `--cpu-moe --load-mode none`, pinned heat prior and hipBLASLt, one R9700
unless stated, one arm at a time.

| arm | upstream | arena | prompt t/s | gen t/s | who served |
|---|---|---|---|---|---|
| `deliv` | -- | `auto` | **1133.5 / 1059.9** | **117.5 / 117.7** | the delivery, `get_ok=1234`, 100 % residency, `mmvq_glu` 317/0 in-place |
| `cpu` | -- | `0` | 313.6 | 22.7 | nobody |
| `upstr` | 5000 | `0` | 370.4 | 51.7 | upstream, 73.34 % hit |
| `both` | 5000 | `auto` | **68.8 / 78.4** | 40.1 / 40.0 | upstream, `get_ok=117` |
| `bothX` | 5000 | `12000` | 61.8 | 39.6 | upstream, `get_ok=0` |
| 2 dev `-sm layer` | -- | `auto` | 93.2 | 98.4 | the delivery |
| 2 dev `-sm layer` | 5000 | `0` | **28.3** | **29.8** | upstream (3.3x slower) |
| 2 dev `-sm tensor` | 5000 | any | -- | -- | **context init fails**: `MoE cache requires a GPU backend` (`llama-moe-cache.cpp:818-819`) |

**Functional, in one configuration.**  With the delivery's arena off, upstream's engine loads, serves routed ops at a
73 % hit rate, reads the same greedy text as the delivery's engine, and beats the pure-CPU arm on both axes
(+18 % prompt, +128 % generation -- it is a decode lever, as upstream documents).  On `-sm tensor` it is not slow, it is
**refused**: the Meta device is not a GPU backend and the throw surfaces as a model-load failure, so the delivery's
primary multi-GPU configuration cannot carry it at all.

**Nothing chooses between them.**  `llama_context` builds upstream's cache on `cparams.moe_cache_size > 0` and the
delivery's arena is sized independently at slab settle; neither consults the other, and the *graph* decides.  With both
on, the routed op reads upstream's bank through its slot map, so the delivery's hooks see `get_ok` 1234 -> 117 (auto)
and -> 0 (explicit arena) while its arena still registers 120 tables, fills all 30 720 slots and keeps the 18 662 MiB
host pool pinned.  Both engines report the **same** device footprint (`7435 MiB self`), so it is not VRAM competition
and not the arena's auto sizing: the delivery pays memory, load time and pinning, and gets no reads.

**What it costs.**  Prompt 14x on one card (1133 -> 69-78) and 3.3x on two; generation 3x / 3.3x.  The fused decode chain
loses its in-place arm (`mmvq_glu` 317/0 -> 0/119, i.e. staged).  `-sm tensor` is refused outright.  Pipeline parallelism
is refused in code when upstream is on (`llama-context.cpp:1147`) but is **inert on every shape measured here** -- a
host-expert model already sets tensor-buffer overrides, so the gate is untestable on a `--cpu-moe`/`-ncmoe` arm and must
not be quoted as a measured regression.  The `-1` abort (`DIAGNOSIS.md`) sits in exactly the configuration where
upstream's engine is the functional one, and `--moe-cache-cpu-share` is inert with the arena on and crashes with it off.

**Coherence and faults.**  Three arms (`deliv`, `upstr`, `both`, `-n 24`) read one text: `96 chars sha=04041e572377`.
`scripts/check-gpu-faults.sh --since "3 minutes ago"` after re-running the abort reads **clean**, and the both/layer logs
scan clean -- the abort is a host-side assert, not a device fault, so a fix has no device state to repair.

**Owed: the attribution of the 14x.**  It survives both obvious candidates -- `MOE_HOST_POOL_MIB=0` (79/40, unchanged)
and `GGML_MOE_HOST_OFFLOAD=0` (79/40, unchanged) -- so it is neither the pinned pool nor the #323 relaxation.  What is
left is the per-op work gated on `moe_cache_enabled()` while upstream owns the op (the prefill heat tally at
`ggml-cuda.cu:11554`, `moe_cache_get_table` per dispatch at `:11564`, the fusion stand-downs at `mmvq.cu:3025` /
`ggml-cuda-try-fuse.cu:1882`) and the loss of the delivery's staging/fusion arms.  It is owed **before** any surface
that keeps both engines (P0 options C/D) can ship with a straight face.

**What it settles for P0** (still the maintainer's): "keep both and only fix the crash" is now measured to be the
*worst* surface -- it legitimises the state where the delivery's cache is inert and the run is 3-14x slower -- while
translating `--moe-cache-mib` (A) or refusing it (B) both have a factual basis.  Issue #494 has not been replied to with
P1/P1b.

---

## 261213.008 (no delivery revision) -- `moe-cache-translation` P1: upstream's `--moe-cache-cpu-share` CPU arm is never BUILT while the delivery's arena is enabled, and the crash is one predicate answering a probe it cannot see whole

**Measurement and campaign records only.  Nothing in `patches/`, no block proposed, no code landed, no `TODO` handle
filed (the maintainer's call).  Docs-only, so `scripts/validate-set.sh` is not owed; the files touched are the
campaign's four, `ENVIRONMENT.md` §1.2, `DIAGNOSTIC.md` §2, `INVARIANTS.md` (r506-wip) and this entry.**

**The question.**  `PLAN.md` P1: name the delivery early-out that absorbs `--moe-cache-cpu-share` when the arena is on,
because with the arena **off** the same option aborts (`GGML_ASSERT(id >= 0 && id < n_expert)`,
`ggml/src/ggml-backend.cpp:3904`) and the campaign had four candidate hooks and no evidence.

**The answer: there is no early-out, and the graph does not contain the consumer.**  Upstream decides whether to build
its per-layer CPU chain by asking every device `ggml_backend_offload_op()` with a **bare** `MUL_MAT_ID` probe -- `op`,
`type`, `ne[]` only, **no `src[0]`** (`src/llama-moe-cache.cpp:1236-1255`).  Block `0008`'s cache-band clause
(`ggml/src/ggml-cuda/ggml-cuda.cu:16170`) answers `true` for that probe while the arena is enabled, so `get_cpu_map()`
returns `nullptr`, `build_lookup` never emits `cpu_ids` and no `-1` id exists.  With the arena off the same probe falls
to the generic rule -- `get_op_batch_size(op) = ne[2] = 2 < GGML_OP_OFFLOAD_MIN_BATCH` -- answers `false`, the chain is
built, and the **real** op, which carries its `src[0]` host-expert weight, is offloaded at any width by the #323 clause
(`:16196-16203`): the readback then meets `-1`.  One predicate, two differently-shaped questions, two answers.

**Evidence** (r506 build, Qwen3.6-35B-A3B UD-Q4_K_M, one R9700, `--moe-cache-mib 5000 --moe-cache-cpu-share 1.0
--cpu-moe --load-mode none`):

* `-lv 5 GGML_SCHED_DEBUG=2`: every `MUL_MAT_ID` node in **both** arms is on `ROCm0` (the CPU arm was never a placement
  question -- the cache-off arm puts it on the GPU too, which is the bug); the cache-off decode graph carries **six**
  routed ops per layer (cached chain + CPU chain) against **three**, and the reserve counts read `nodes 3833 / 4340,
  splits 123 / 162` against `3826 / 4060, splits 120 / 42`.
* A temporary `LLAMA_LOG_INFO` in `build_lookup` (reverted, no delivery change): `cpu_share=1.000 n_zero=8` in both
  arms, `cpu_map=no` **441/441** with the arena on and `cpu_map=yes` **242/242** with it off.
* The early-outs the campaign listed are all **0** in the running arm: `takeover=0 decline_all=0 get_ok=0`, `fills=0`,
  `staged in-place: set=0 served=0 declined=0` -- because no host expert table is ever a split input.
* `moe_cache_enabled() == false` is the trigger, and it is broader than an explicit `0`: `MOE_EXPERT_CACHE_MIB=auto` (or
  any non-numeric value) is `atoll`-parsed as `0` (`moe-expert-cache.cu:1764`) -- measured, aborts identically -- and
  `g_enabled` is also cleared at run time by the non-slot-uniform check (`:7694`), the GTT cap refusal (`:7722`) and the
  shared-pool/APU guard (`:8014`, `:8026`).  So the crash is on a **supported** configuration (the documented
  "no VRAM for an arena" arm), not only on a foreign graph.
* `LLAMA_ARG_MOE_CACHE_CPU_SHARE` reproduces it (env form, same site), and upstream's own `impl:` line reads `(0 on the
  CPU)` in every arena-on arm.
* The arm that **honours** the option: arena off **plus** `GGML_MOE_HOST_OFFLOAD=0` -- `ubatch <= 8: hits = 2338,
  misses = 1811 (431 on the CPU)`.  So the share is not inert by nature here; it is inert while the #323 relaxation,
  which is on by default, overrides the workload-size rule for a host-expert routed op.
* Text visibility, four running arms, pinned (`MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`, no `-lv`): all
  `110 chars sha=461ca8cd0e88`, **including the arm where the CPU really computed 431 misses**.  No text gate can grade
  this class; the censuses are the oracle (the campaign's warning, now measured).

**What this changes in the campaign.**  `PLAN.md` P1 is closed and P2's two candidates are re-costed: the tolerant half
(skip `id < 0`) is no longer protection for a foreign graph -- it fixes a supported configuration, owed whatever the
surface decision -- and the semantic half has a named detector (the probe and the real op must agree) instead of a
heuristic.  P1 also settles open questions 2-4: no fill state can reach the share while the arena is on (the chain is
absent before any fill), the env spellings abort too, and `cpu_map[e] = -1` (`llama-moe-cache.cpp:1371`) is the tree's
only negative routing id (the slot maps' `0xff` resolve into the cache's *device* banks, never a host table).

**The maintainer's point, recorded**: this delivery does allow CPU processing of a routed op, but by **workload size**
(`GGML_OP_OFFLOAD_MIN_BATCH`), never by expert -- which is exactly why upstream's per-expert `--moe-cache-cpu-share` has
no mapping here, and why a fix must restore a *width* decision rather than invent an expert selection.

**Owed, and blocked on the maintainer**: `PLAN.md` P0's five decisions (the surface shape, whether upstream's engine
stays CLI-reachable, one block or two for the crash, a `TODO` handle, and the issue's `not-a-bug` label).  The crash fix
itself is owed whatever those answers are.  Issue #494's reply has not been updated with P1's finding.

---

## 261213.007 (r506) -- the release actions: tag `v19-8e821c729-r506`, delivery push, CI green, fork re-cut (tip `c9ea36152`, tree `982c1796`), images verified, PR #496 answered and closed

**Tagged and pushed** `v19-8e821c729-r506` (annotated, on the fold commit), `main` pushed to the same commit, and the tag
pushed.

**CI green** on the tag and on `main`: `Validate delivery set` 2 m 25 s / 1 m 36 s and `Release patch set` 20 s, both
`success`.

**Fork re-cut** with `scripts/fork-refresh.sh --push --yes`: the 20 default blocks applied strictly at `8e821c729`, the
applied **tree matched `release.json`** (`982c1796`) and the canonical **tip `c9ea36152`** was reproduced by the apply
(not typed), then `rdna-boosts` was force-with-lease pushed to `git@github.com:stew675/llama.cpp.git` (lease read remote
`f73ae8bd2`).  `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`c9ea361520fac627005d2a53da4cf699cdad3550` = `.tip`.

**Gate evidence** is recorded against the tree (`scripts/gate-evidence.sh list --tree 982c1796`): `validate-set`,
`check-credit`, `check-windows-portability`, `check-gen-docs`, `check-rung-file-sets`, `check-shlib-symbols`,
`gate-prefill-logits` (**0.000000 / 100.000 %**), `gate-kv-window-split` (every arm), `gate-optional-build` (gate 47,
cumulative optional tree `51ca5768`), `gate-coherence-text` (`7e6229b260f6`, identical to the r505 build),
`gate-host-expert-slab-smoke`, and `preproc-neutrality` (both TUs, both passes).  The list is what a later promotion
step reads instead of re-buying the review's arms (`MANIFESTS.md` rule 0).

**Images.**  The radiance worker watcher saw the tag at 09:30 and pushed at 09:35:13 (log
`~/.cache/rdna-containers/build-v19-8e821c729-r506.log`); the read-back `scripts/build-containers.sh --verify-only` run
**on the worker** (the box that has the image, so no multi-GB pull): **all 6 tags for `v19-8e821c729-r506` resolve** at
`sha256:2fb17aa7f7ad`, every moving tag (`latest`, `rocm-10.2`, `rocm-10.2-8e821c729`, `full-rocm-10.2`,
`full-rocm-10.2-8e821c729`) carries this release, and the published `/app/libggml-multi-ar.so` covers every image
architecture (`gfx1030 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201`).

**Answered on the PR.**  #496 received the assessment (the mechanical claims reproduced, the misquoted guard in its
commit message/PR body/README, the two corrections made in the fold, the slab extension and the validation now asked of
the contributor there, and the `ggml_cuda_slab_peer_copy_ok()`-does-not-know-about-regions note) and was **closed as
folded**, with a follow-up directed to a new PR cut against the current release tree rather than a reopened branch.

**Still owed by the contributor** (asked on the PR, not tracked as a `TODO`): whether `GGML_CUDA_SLAB=1` now works on
WDDM with the peer grant skipped.  The delivery's slab default there stays 0 until that measurement exists.

## 261213.006 (r506) -- PR #496 folded: the Windows WDDM peer `hipMemSetAccess` crash is gone from BOTH VMM map sites (region + slab), a platform guard proved neutral with the preprocessor

**Delivery change on top of r505 (new revision `r506`).**  Contributor PR #496 (`@zhq445078388`, their latest in the WDDM
series), split out of their #491 as a standalone 5-line fix: on Windows HIP, `hipMemSetAccess` access-violates
(`0xC0000005`) inside `amdhip64_7.dll` the moment it is handed a **NON-OWNER** device descriptor, so `vmm_map()`'s
best-effort *peer* grant killed any 2+-GPU `--kv-window` run before its first token (`-sm layer` and `-sm tensor`);
their measurement is that the OWNER descriptor succeeds (1-GPU `--kv-window` worked all along).

**Assessed first, and two things in the submission needed correcting.**  Its mechanical claims hold exactly -- applying
it to a fresh r503 apply reproduced the claimed result tree `522be44a02d1` byte for byte, and the TU is unchanged
r503 -> r505 so it applies to the current tree too.  Its *prose* did not: the commit message, the PR body and the
`wip/` README all state the guard as `#if !defined(_WIN32) || defined(GGML_USE_HIP)`, which is TRUE on Windows HIP and
therefore fixes nothing; the code says `|| !defined(GGML_USE_HIP)`.  And the root cause is already in this repo's
record one layer down: `INVARIANTS.md` r493 has `hipMemSetAccess() + 0x3F` / `0xC0000005` in `amdhip64_7.dll` as the
reason `GGML_CUDA_SLAB` defaults off on Windows HIP -- the *same* driver fault, at the *same* shape of call.

**The fold (the maintainer's decisions: fold with the corrections, and extend it to the second site).**  Both
best-effort peer loops now skip on Windows HIP, spelled positively (`#if defined(_WIN32) && defined(GGML_USE_HIP)` +
`#else`, the form the rest of the backend uses) and each with a one-time `-lv 4` INFO line, because on Windows a text
hash cannot show which branch ran:

* **block `0007`** -- `ggml-cuda-vmm-region.cu`'s `vmm_map()` (+16 lines).  Owner access is what a region needs in
  the delivery's shapes: a tensor-split child runs its own attention against its own KV shard (no peer-memory FA
  path exists) and the window's spill is a device-local kernel, so the peer grant was defensive -- and WDDM
  grants no GPU-to-GPU peer access anyway.  That the skip is safe on WDDM is the contributor's arms (2x R9700,
  `--kv-window` at `c=32768`/W=8192 and `c=524288`/W=131072, `-sm layer` **and** `-sm tensor`, a 15 461-token
  prompt, no crash).
* **block `0012`** -- `ggml-cuda-slab.cu`'s `ggml_cuda_vmm_map_phys()` (+14 lines), which is the call site r493
  recorded crashing.  The maintainer's extension: with the peer grant skipped, `granted` keeps the owner bit only, so
  `ggml_cuda_slab_peer_copy_ok()` answers "stage" for every pair and cross-device copies take the pinned-host path it
  exists for.  The slab's Windows **default** is untouched (`GGML_CUDA_SLAB` stays 0 there); this only removes the
  peer-grant crash, so `GGML_CUDA_SLAB=1` on Windows now reaches the owner grant, which is the contributor's to
  measure -- asked on the PR rather than assumed.

**The instrument is the preprocessor, and no gate here can see this class** (`AGENTS.md`, the platform-guard row;
`INVARIANTS.md` r479 item 4).  Both TUs, both passes (`clang -E` and `+ -Xclang -fcuda-is-device`, the real compile
flags from `compile_commands.json`): the token streams are **byte-equal** -- the only difference is one `# line` marker
and a blank line, no token and no `__LINE__` (neither TU has an abort site).  The Windows branch parses
(`-D_WIN32 -fsyntax-only`, 0 errors, 0 diagnostics from either TU) and the INFO line is really in the Windows stream.

**Measured here** (gfx1201, ROCm 10.2, `all` build): greedy text **`7e6229b260f6` before and after** (4B Q8_0, 1 GPU,
`-n 24`); `gate-prefill-logits` **0.000000 / 100.000 %**; `gate-kv-window-split` **PASS on every arm** (win3/win2,
the uneven 60/40 split, `win2fine`, the 1M-context `big2`, the MTP arms, the 1-device arms, the `fit-*` arms) -- the
only Linux instrument that exercises `vmm_map`, run as the belt to the preprocessor's braces; a **slab-armed
host-expert smoke** (35B-A3B Q8_0, 3 devices `-sm layer`, `-ncmoe 48`) which mapped all three slabs and took the
documented peer-refusal fallback (`the driver refused peer access to the 27.31 GiB slab range`, text `1ca6c96863a6`);
`check-gpu-faults` clean; `gate-optional-build` (gate 47) PASS on the new cumulative optional tree `51ca5768`;
`check-shlib-symbols` 16/16; `check-gen-docs` ok; `check-rung-file-sets` 0 unexplained (22 blocks, 1437 files, 241
defines, 654 envs, 18 options unchanged); `check-credit` clean; `validate-set` OK.

**New artifacts.**  tree `982c1796`, canonical tip `c9ea36152` (derived by `make-release.sh` from an apply, not
typed), optional tree `51ca5768`, all 22 patch hashes re-cut.  Blocks `0007` and `0012` already carry the
`Co-authored-by: yikuaier` trailer from r493's fold, so the credit is real in both patches this landed in.
`INVARIANTS.md` r506 records the driver fact, the "`ggml_cuda_slab_peer_copy_ok()` does not know about regions"
latent gap, and the narrowed meaning of the slab's Windows default.

## 261213.005 (r505) -- the release actions: tag `v19-8e821c729-r505`, delivery push, CI green, fork re-cut (tip `f73ae8bd2`, tree `326cc7e0`), PR #495 answered and closed

**Tagged and pushed** `v19-8e821c729-r505` (annotated, on `294060db`), `main` fast-forwarded to the same commit, and the
tag pushed.

**CI green** on the tag and on `main`: `Validate delivery set` 1 m 34 s / 1 m 39 s and `Release patch set` 24 s, both
`success`.

**Fork re-cut** with `scripts/fork-refresh.sh --push --yes`: the 20 default blocks applied strictly at
`8e821c729`, the applied **tree matched `release.json`** (`326cc7e0`) and the canonical **tip `f73ae8bd2`** was
reproduced by the apply (not typed), then `rdna-boosts` was force-with-lease pushed to
`git@github.com:stew675/llama.cpp.git`.  `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`f73ae8bd2faaa998d19f22cf8272e39d9eed696d` = `.tip`.

**Gate evidence** is recorded against the tree (`scripts/gate-evidence.sh list --tree 326cc7e0`): `validate-set`,
`check-credit`, `check-rung-file-sets`, `check-windows-portability`, `check-shlib-symbols`, `check-gen-docs`,
`gate-optional-build` (gate 47, cumulative optional tree `3b037571`), `gate-hc-fusions` (every hard arm
byte-identical, sha `23c1d83b83e6`, on the default **and** on `GGML_CUDA_HC_NT_STORE=1`),
`gate-prefill-logits` (**0.000000 / 100.000 %** against a base recorded from the r504 build -- the default tree is
numerically identical), `test-backend-ops-mul-mat-id`, `gate-arch-variants` (gfx1100 on `fingon` and gfx1151 on
`halo`: both build the folded change and are **inert** with the arm ON -- same greedy text as arm off, and the op
matrix's census reads `f16=0 / f16_declined=76` on both), and the arm's own **cost** as `REPORTED` (mean KLD
0.022948 / 96.235 %), which is not a pass criterion -- it is why the arm is opt-in.

**Answered on the PR.**  #495 received the assessment (the direction measurement that fails to transfer, the two
layout pairs with no op case, the missing switch on the hc store policy, the `float4` alignment gap, and what would
make it a default) and was **closed as folded**.

**Images.**  The ROCm 10.2 line is built and pushed **off-host** by the radiance worker watcher, which polls the new
tag; `scripts/build-containers.sh --verify-only` is the read-back that proves the moving tags resolve (a push exit
status is not proof -- issue #364).  Verified at 2026-12-13: **all 6 tags for `v19-8e821c729-r505` resolve**
(`sha256:eecdd14c2c6f`), every moving tag (`latest`, `rocm-10.2`, `rocm-10.2-8e821c729`, `full-rocm-10.2`,
`full-rocm-10.2-8e821c729`) carries this release, and the published `/app/libggml-multi-ar.so` covers every image
architecture (`gfx1030 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201`).

**Still owed for anyone promoting the IQ arm to a default** (recorded in `MANIFESTS.md` gate 0006/0012, not tracked
as a `TODO`): the MTP four-axis protocol and `llama-batched-bench -npl 1,4,8` for the verify batch, because the
kernel serves `n > 1` routed GEMMs as well as prefill.  The delivery's supported configuration does not reach it.

## 261213.004 (r505) -- PR #495 folded as an OPT-IN: the routed-expert f16 GEMM reaches `IQ2_S`/`IQ3_XXS`/`IQ3_S`/`IQ4_XS`/`IQ4_NL`/`Q2_0` (default OFF), and the hc store policy ships default off behind `GGML_CUDA_HC_NT_STORE`

**Delivery change on top of r504 (new revision `r505`, not yet tagged).**  Contributor PR #495
(`@zhq445078388`), split out of their #491 so the non-KV work could be judged without
`campaign/fa-tu-decoupling`.  Two changes in one PR, and they are different kinds of change:

* **the routed-expert f16 GEMM's IQ / Q2_0 coverage** -- `mmq-moe-kq-f16.*` (block `0006`) widened from the three
  k-quant layouts to the six IQ/Q2_0 ones, with the fused `{gate, up, SwiGLU}` triple on both families, a `J = 64`
  4+4 warp-split fused kernel (warps 0..3 gate, 4..7 up, the gate accumulators exchanged through the dead `ytile`
  LDS) and a `J = 64` down kernel with a flat F32→F16 pre-pass, taken above 24 tokens per expert; the `mmq.cu`
  pair-fuse matcher (block `0012`) now asks `ggml_cuda_moe_kq_f16_type_ok()` instead of a literal type list.
* **an hc store policy** -- non-temporal stores for `hc_combine_norm_f32`'s `out_res`/`out_xn` plus `float4` loads
  (`hyperconn.cu`, block `0012`).

**The ruling (the maintainer's, 2026-12-13): the IQ arm is opt-in, the hc store policy is default off.**  The
numbers behind it, all measured here (`benchmarks/r505-iq-moe-kq-f16-optin.md`; IQ3_S, 3 devices `-sm layer`):

| arm | result |
|---|---|
| greedy text, arm unset vs the r504 build | `8975ff65a33c` = `8975ff65a33c` -- **the default tree is bit-identical** |
| greedy text, `_IQ=1` | `e82e1992943a` (value change, expected) |
| greedy text, `_J64=0` / `_GLU=0` / `HC_NT_STORE=1` | `e82e1992943a` / `e82e1992943a` / `8975ff65a33c` -- all three bit-identical, as claimed |
| `gate-prefill-logits --ab "GGML_CUDA_MOE_KQ_F16_IQ=0"` | **mean KLD 0.022948 / 96.235 % top-p** (limit 0.005 / 98.0 %) |
| `llama-perplexity` wikitext c512x40 | f16 **2.7355 ± 0.0529** vs MMQ **2.7238 ± 0.0525** -- no closer to the reference |
| pp4096 `-ub 2048` | 2376.0 → **2682.7 t/s (+12.9 %)**; `_J64=0` 2625.0 (+2.2 % is the J=64 tile); tg flat |
| pp4096 at the tool's ubatch | 1617.1 → 2027-2079 t/s (**+25 %**) |
| hc store policy, pp4096 | neutral (+0.5 % at best over two runs a side), tg flat |

So the r494 direction argument **does not transfer**: MMQ keeps the IQ grid/sign codes exact and quantises only the
activation, while this kernel rounds the dequantized weight *and* the activation to f16 -- and the PPL point agrees.
A path over the KLD limits is never a default (`GGML_CUDA_MMB_FP8` is the same rule), so
`GGML_CUDA_MOE_KQ_F16_IQ=1` opts in and `GGML_CUDA_MOE_KQ_F16_J64` is the width knob inside that arm.  The hc store
policy is accepted **default off**: bit-identical, neutral here, and its −4.8 % on the kernel's own time is the
contributor's Windows / 2-card measurement, which this repo does not validate.

**What the fold added (the corrections, all in this change).**  The `_IQ` default inverted; the **8-expert
`MUL_MAT_ID` cases `IQ2_S` and `IQ3_XXS` never had** -- every case those layouts carried used 4 experts, which
`mmq_rdna3_5_id_n_experts_ok()` (≥ 8) declines, so the census read `f16=0` and two of the six new layouts had no op
oracle at all (with the cases the arm reads `f16=4` and 20/20 pass at NMSE ≤ 5e-4; switch off, `f16=0/declined=6`);
`GGML_CUDA_HC_NT_STORE` (the submission had no switch and no census, so it could be neither A/B'd nor bisected); the
`float4` load alignment predicate for `block_out`/`res` (the fast path opened on `vec4`, which checks `dst`/`xn`/`gamma`
and must not be tightened -- it also selects the reduction grouping); and the fold itself: `0006` for the two kernel
files, `0012` for `mmq.cu`, `hyperconn.cu` and the tests, by the last-toucher rule.

**Re-cut.**  `git commit --fixup` + `rebase --autosquash` into the two block commits, `make-patches.sh`, and the
optional artifacts `0100`/`0101` re-cut against the new default tree (they drift with it, gate 47).  `release.json` =
`v19-8e821c729-r505`, tip `f73ae8bd2` (derived by `make-release.sh`, never typed), tree `326cc7e0`, `optional_tree`
`3b037571`.

**Records.**  `INVARIANTS.md` r505 (five items: the layout argument, the op-coverage/census rule, the tiling oracle,
the vector-load alignment rule, the unvalidated default-off arm); `patches/README.md` 261213.004; `DIAGNOSTIC.md`
§53 (the two switches) and §45 (the hc store row); `ENVIRONMENT.md` §53/§7; `CONTRIBUTORS.md` (PR #495, **register**);
`benchmarks/r505-iq-moe-kq-f16-optin.md`.

## 261213.001 (no delivery revision) -- `wip/` campaign audit: the frozen two-arm artifact is archived out of `wip/`, and the index and the day file are repaired

**Scope.**  This repo's records only.  **No patch artifact changed** — `patches/*.patch`,
`rdna-boosts-all.patch`, `release.json` and `optional/*/*.patch` are untouched, so `scripts/validate-set.sh` is not
owed; the one check this change owes is `scripts/check-credit.sh`, because `patches/README.md` (a file it reads)
lost a stale pointer.  It is green.

**The decision (the maintainer's, 2026-12-13).**  `wip/prefill-decode-arms/` moves out of `wip/`: the two-arm
server's work is `wip/prefill-decode-arms-v2/`, which is self-contained, so a frozen r382 artifact sitting beside
it only made `wip/` claim two entries for one feature.  It goes to
[`archive/work/prefill-decode-arms/artifact-r382/`](archive/work/prefill-decode-arms/artifact-r382/README.md) — a
subdirectory of the existing r346 promotion record, not a replacement of its `README.md`, so the two same-named
things (the promotion record and the frozen candidate) stay separate.  This supersedes the 2026-12-03 pass that put
it back in `wip/` (261203.014): that pass was right that the artifact is not a finished campaign and must not be
read as a design reference, and wrong only about where a frozen reproduction belongs.  The artifact is still
**frozen as a code reproduction, never applied**, and its STEP 1 role for v2 is unchanged — v2's reading rules now
name the new path.

**What moved with it (a stale pointer is the defect this pass exists to avoid).**  `AGENTS.md` (the block-numbering
policy paragraph and the apply example), `MANIFESTS.md` (the counts paragraph, the withdrawal paragraph, and gates
17/39), `patches/README.md` (the `beta/` note), `TODO.md` (#378's row and its §378 experiment line),
`ENVIRONMENT.md` §23, `GREEDY-PURITY.md` (the "four referents for block 17" note and §105/§106/§107's records),
`INVARIANTS.md` (r346's withdrawal fact, r352's reproduction check, the five "no delivery revision" lines it
attributed to the old path, and r371-wip's record), `beta/README.md`, `scripts/gate-arms-spec.sh`'s comment, and the
v2 project's `README.md`/`HANDOVER.md`/`PLAN.md` (including STEP 12: a v2 candidate is cut into `beta/`, the holding
area for a candidate cut against the CURRENT tree, because there is now nothing in `wip/` for it to replace).
Delivery code comments in `patches/0001-*` and `rdna-boosts-all.patch` still say `wip/prefill-decode-arms`: they are
immutable artifacts and were not touched (the same rule the 261203.014 pass applied).

**The audit this came out of (21 directories -> 20).**  What is functionally finished and already archived, what is
open, and what is deliberately parked was checked directory by directory against `wip/CAMPAIGNS.md`, `TODO.md` and
the campaigns' own status banners.  Two **index defects** were found and one was fixed here:

* `mtp-vocab-oracle/` (**OPEN**, seeded r464, `TODO` #461) had **no row in the table** — only its top-of-file banner;
  its row is added (the table's contract is one row per directory).
* `spec-draft-mtp-vocab-relaunch/` is **CLOSED at r447** (2026-12-07, `WORKLOG.md` 261207.009) and holds only the
  `d2t` fixture generator, and it has **neither a row nor an archive move**.  Reported, not acted on: moving a
  closed campaign is a record decision (its one artifact is a tool two records point at, so the moves and the two
  pointer fixes go together).

**Two record repairs, both found while rolling the day over.**

1. **The 261212 entries rolled over** to [`archive/worklog/WORKLOG-20261212.md`](archive/worklog/WORKLOG-20261212.md)
   (27 entries, `261212.001`-`261212.027`) with its index row, at this day's first entry.
2. **A stranded tail was returned to its entry.**  Two paragraphs that belong to `261128.002` (the release-note
   block range being hardcoded, and the `RDMA-class` wording nit in r375's comment) had been left **after**
   `WORKLOG.md`'s archive index when that day was rolled over: they were in no day file at all.  They are restored
   into `archive/worklog/WORKLOG-20261128.md` at their entry, with a dated note, and removed from `WORKLOG.md`'s
   tail.  A reader of the index was previously the only one who could find them.

**Reported (the maintainer ruled on every one of these the same day — see `261213.002`).**  The bullets
below are the findings as reported; the ruling is that entry, and this list is corrected by it (two archives, a
corrected row and a re-issued handle; `bimodal-slab/` stays open and `batch-composition-determinism/` was archived
later the same day, `261213.003`).

* `wip/fp8-support/` still says it is "tracked as `TODO` **#116**", and `TODO.md` **no longer carries that handle** —
  it was deleted on 2026-12-11 (`af50d191`, "Remove parked FP8 E4M3 entry") with no `WORKLOG` entry, so the
  campaign's permanent handle and its `CAMPAIGNS.md` row both point at nothing.  The subject is not untouched by the
  delivery either: r503 landed an opt-in RDNA4 **FP8 E4M3 dense GEMM** (`GGML_CUDA_MMB_FP8`, default off, and the
  `fp8ce` all-reduce wire was refuted at r504), which is an FP8 *compute path for int-quantized weights* and not the
  campaign's FP8 **weight type** + HF `safetensors` conversion — so "superseded" is not a fair reading of either.
  Closing the campaign (or re-issuing its handle) is a decision, and its record is a `WORKLOG` entry.
* `wip/issue-388-389/` is **CLOSED at r381** and says so in both the banner and the table, but it stays in `wip/`
  with its harness; `wip/moe-cpu-overlap/` is the only directory the table marks **RETAINED DELIBERATELY**.  If the
  harness is the reason, that is worth saying in the same way; otherwise the five visit arms belong with the
  benchmark that cites them (`benchmarks/2026-11-29-stage-fill-keepup.md` §"Harness").
* `wip/bimodal-slab/` is the assessment whose one shippable finding (**S**, the arena sizing) **shipped at r292**, and
  its table row still reads "S is a beta candidate, nothing in `patches/`".  The remaining items in its §9 are
  decisions (**A** decline the mode, **C** reopen on a 16 GiB card, **D** fold the sizing facts into
  `INVARIANTS.md`), none taken.  Either the row is brought up to date or the directory closes.
* `wip/batch-composition-determinism/` is a **finished study** — PR #383 rejected as superseded (with measurements
  proving it inert), issue #384 answered as the delivery's documented trade — marked `OPEN`.  It reads like a
  retained record (the instruments are what a revived submission would be judged with), not open work.
* **Deliberately parked, unchanged:** `ple-residency/`, `vram-resident-slots/`, `fp8-support/` (now handle
  `#472`), `prefill-decode-arms-v2/` (in progress), `bench-56gb/` (the rig other campaigns measure on).

**Verified.**  `scripts/check-credit.sh` green; `git grep` finds no live `wip/prefill-decode-arms/` pointer outside
dated records (`archive/worklog/`, `archive/docs/`, `archive/work/` campaign narratives) and the immutable delivery
artifacts; `wip/CAMPAIGNS.md` then carried 19 rows for 20 directories, the one exception being the closed
`spec-draft-mtp-vocab-relaunch/` reported above (`261213.002` archives it, so both sides of the audit close
with rows == directories).

## 261213.002 (no delivery revision) -- the maintainer's rulings on the `wip/` audit: two archives, a corrected row, and `TODO` #472 re-issued

**Scope.**  This repo's records only.  **No patch artifact changed** (`patches/*.patch`,
`rdna-boosts-all.patch`, `release.json`, `optional/*/*.patch` all untouched), so `scripts/validate-set.sh` is not owed;
`scripts/check-credit.sh` is owed for `patches/README.md` and is green.  Carries out the rulings on the findings
reported in `261213.001`, which see for the audit table.

**ARCHIVED — `issue-388-389/`** -> [`archive/work/issue-388-389/`](archive/work/issue-388-389/README.md).  Closed at
r381; the directory existed only for its harness and five visit arms, and keeping a closed campaign in `wip/` is
what the WIP rules forbid (only `moe-cpu-overlap/` is marked RETAINED DELIBERATELY, and this is not one).  The
benchmark that cites them now points at the archived path
(`benchmarks/2026-11-29-stage-fill-keepup.md` §"Harness"), and the README's own `cd` line moved with it.  Dated
`WORKLOG` references keep the path that was correct when they were written.

**ARCHIVED — `spec-draft-mtp-vocab-relaunch/`** ->
[`archive/work/spec-draft-mtp-vocab-relaunch/`](archive/work/spec-draft-mtp-vocab-relaunch/README.md).  CLOSED at
r447 and it had neither a table row nor an archive move: it held one survivor, the `d2t` fixture generator, which
travels with it and stays runnable in place.  The one live pointer to it moved too
(`archive/work/upstream-rebase-261206/HANDOFF.md`); the `WORKLOG` 261207.009 and 261212.* records keep the old path
as a historical location.  `wip/CAMPAIGNS.md` now reads **18 rows for 18 directories**.

**CORRECTED — `bimodal-slab/`'s table row.**  It still called the arena sizing fix **S** a "beta candidate, nothing
in `patches/`" forty revisions after S shipped as a block-09 amendment (r292,
`archive/work/arena-steady-sizing/`, kill switch `MOE_EXPERT_CACHE_STEADY_REARM=0`).  The row now says what shipped,
what is actually left (the §9 decisions **A** decline the mode / **C** reopen on a 16 GiB card / **D** fold §3.5's
sizing facts into `INVARIANTS.md`, plus the one arm §9 says to measure before S is called done: the **disk/`DIO`
tier** sweep, which the partial-pool arm does not substitute for), and the maintainer's note that the campaign is
**deprioritised by other work, not abandoned**.  The directory stays open.

**RE-ISSUED — `TODO` #472 (the native FP8 E4M3 campaign).**  `wip/fp8-support/` still cited `#116`, which was deleted
from `TODO.md` on 2026-12-11 (`af50d191`) with no record, so both the campaign README and its `CAMPAIGNS.md` row
named a handle that resolved to nothing.  The maintainer's ruling: the subject is **parked and low priority, not
dead** — re-issue it.  `#472` is now a PARKED row with a `## 472.` body that restores the deleted scoping (the
weight type and the HF conversion path, the port's state, gate 2's 0.69x Q8_0 failure, the five resume actions),
the campaign README names it, and the next free handle is `#473`.  The row also records what this is **not**: r503's
`GGML_CUDA_MMB_FP8` dense GEMM is a compute path for int-quantized weights, so it neither closes nor supersedes a
campaign whose subject is an FP8 *weight type* an `/llm/models/.../FP8/` checkpoint needs to load at all.

**LEFT OPEN at this point, ruled on later the same day:** `batch-composition-determinism/` — the maintainer read it and
had it archived (`261213.003`).  For the record it is the two assessments of 2026-11-28 — contributor PR #383's
fair-share rotation rejected as superseded by r373 (measured inert: the patched build reproduces the unmodified
build's hashes bit for bit) and issue #384's 9..16-row verify-band report answered as the delivery's documented trade
(`GREEDY-PURITY.md` §11/§63), with both instruments (`fair-share-repeat.py`, `mulmat-width-probe.cpp`) kept in the
directory.

**Verified.**  `scripts/check-credit.sh` green (55 handles, 122 rows, 0 debt); `wip/CAMPAIGNS.md` reads 18 rows for
18 directories; no live `wip/issue-388-389/` or `wip/spec-draft-mtp-vocab-relaunch/` pointer remains outside dated
records; `TODO.md`'s open list carries `#378` and `#472`, its numbering note names `#473` next, and the deleted
`#116` is named only as history.

## 261213.003 (no delivery revision) -- `batch-composition-determinism/` archived: a closed study is a retained record, not an open campaign

**Scope.**  This repo's records only.  **No patch artifact changed**, so `scripts/validate-set.sh` is not owed;
`scripts/check-credit.sh` is owed for `patches/README.md` and is green.  Amendment to `261213.001`/`261213.002`, which
listed this directory as the one finding still awaiting a ruling.

**ARCHIVED — `batch-composition-determinism/`** ->
[`archive/work/batch-composition-determinism/`](archive/work/batch-composition-determinism/README.md).  It was never
open work: both questions it was seeded for were answered on 2026-11-28 and neither produced a delivery change.
Contributor **PR #383**'s fair-share rotation restart is **rejected as superseded** — r373 (PR #376) made a share pass
divide `budget_before`, so two prompting slots read `1024/1024` on every step and `slot_next` has no reachable input
left at the default `LLAMA_SERVER_PREFILL_SKEW=1`; the patch applies to r378 and is **measured inert** (the patched
build reproduces the unmodified build's two text hashes bit for bit, and `-lv 5` reads `budget = 1024 1024` on every
prefill step).  **Issue #384**'s 9..16-row verify-band report is the delivery's **documented trade** —
`GREEDY-PURITY.md` §11 (`W = 1..8` one logits class, `9..16` another, with FA off too), §63 (a two-slot co-batched pair
is not a determinism statement), `INVARIANTS.md` r377, and `LLAMA_SPEC_ALIGN_WIDTH_BAND` aligning two sequences'
verify batches **by design** — and the report's per-type claim is corrected by measurement: 12 quantized types read
`N = 1..8` bit-identical with the first difference at `N = 9`, `q4_1`/`q5_1` are in-band pure on r378/ROCm 10.2, and
a weight whose output-row count is not a multiple of 128 keeps `N = 1..16` one class through the default-on dense
MMVQ band (so the pure verify width is 8 rows *on the shapes that leave MMVQ at 9*, up to 16 on the band's shapes).

The directory stays as the **retained record** a revived submission would be judged with, which is why the two
instruments travel with it — `fair-share-repeat.py` and `mulmat-width-probe.cpp`, both runnable in place, with the
README's reproduction commands repointed at the archived path.  Its banner says what closing it means and
`GREEDY-PURITY.md` §11's pointer to the probe moved with it.  Dated `WORKLOG` records keep the path that was correct
when they were written (`261128.011`).

**`wip/` is now 17 directories for 17 table rows** — the audit that began at `261213.001` closes with no defect left
in the index: every directory has one row, every row has a directory, and nothing in the table is a closed campaign.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
| 2026-12-12 | 27 | `261212.001-261212.027` | [`WORKLOG-20261212.md`](archive/worklog/WORKLOG-20261212.md) |
| 2026-12-11 | 22 | `261211.001-261211.022` | [`WORKLOG-20261211.md`](archive/worklog/WORKLOG-20261211.md) |
| 2026-12-10 | 25 | `261210.001-261210.025` | [`WORKLOG-20261210.md`](archive/worklog/WORKLOG-20261210.md) |
| 2026-12-09 | 10 | `261209.001-261209.010` | [`WORKLOG-20261209.md`](archive/worklog/WORKLOG-20261209.md) |
| 2026-12-08 | 17 | `261208.001-261208.017` | [`WORKLOG-20261208.md`](archive/worklog/WORKLOG-20261208.md) |
| 2026-12-07 | 29 | `261207.001-261207.029` | [`WORKLOG-20261207.md`](archive/worklog/WORKLOG-20261207.md) |
| 2026-12-06 | 22 | `261206.001-261206.022` | [`WORKLOG-20261206.md`](archive/worklog/WORKLOG-20261206.md) |
| 2026-12-05 | 9 | `261205.001-261205.009` | [`WORKLOG-20261205.md`](archive/worklog/WORKLOG-20261205.md) |
| 2026-12-04 | 17 | `261204.001-261204.017` | [`WORKLOG-20261204.md`](archive/worklog/WORKLOG-20261204.md) |
| 2026-12-03 | 16 | `261203.001-261203.016` | [`WORKLOG-20261203.md`](archive/worklog/WORKLOG-20261203.md) |
| 2026-12-02 | 20 | `261202.001-261202.020` | [`WORKLOG-20261202.md`](archive/worklog/WORKLOG-20261202.md) |
| 2026-12-01 | 11 | `261201.001-261201.010` | [`WORKLOG-20261201.md`](archive/worklog/WORKLOG-20261201.md) |
| 2026-11-30 | 27 | `261130.001-261130.040` | [`WORKLOG-20261130.md`](archive/worklog/WORKLOG-20261130.md) |
| 2026-11-29 | 41 | `261129.001-261129.040` | [`WORKLOG-20261129.md`](archive/worklog/WORKLOG-20261129.md) |
| 2026-11-28 | 23 | `261128.001-261128.023` | [`WORKLOG-20261128.md`](archive/worklog/WORKLOG-20261128.md) |
| 2026-11-27 | 27 | `261127.001-261127.027` | [`WORKLOG-20261127.md`](archive/worklog/WORKLOG-20261127.md) |
| 2026-11-26 | 10 | `261126.001-261126.010` | [`WORKLOG-20261126.md`](archive/worklog/WORKLOG-20261126.md) |
| 2026-11-25 | 16 | `261125.001-261125.016` | [`WORKLOG-20261125.md`](archive/worklog/WORKLOG-20261125.md) |
| 2026-11-24 | 17 | `261124.001-261124.017` | [`WORKLOG-20261124.md`](archive/worklog/WORKLOG-20261124.md) |
| 2026-11-23 | 27 | `261123.001-261123.027` | [`WORKLOG-20261123.md`](archive/worklog/WORKLOG-20261123.md) |
| 2026-11-22 | 40 | `261122.001-261122.040` | [`WORKLOG-20261122.md`](archive/worklog/WORKLOG-20261122.md) |
| 2026-11-21 | 22 | `261121.001-261121.022` | [`WORKLOG-20261121.md`](archive/worklog/WORKLOG-20261121.md) |
| 2026-11-20 | 7 | `261120.001-261120.007` | [`WORKLOG-20261120.md`](archive/worklog/WORKLOG-20261120.md) |
| 2026-11-19 | 8 | `261119.001-261119.008` | [`WORKLOG-20261119.md`](archive/worklog/WORKLOG-20261119.md) |
| 2026-11-18 | 12 | `261118.001-261118.012` | [`WORKLOG-20261118.md`](archive/worklog/WORKLOG-20261118.md) |
| 2026-11-17 | 9 | `261117.001-261117.009` | [`WORKLOG-20261117.md`](archive/worklog/WORKLOG-20261117.md) |
| 2026-11-16 | 8 | `261116.001-261116.008` | [`WORKLOG-20261116.md`](archive/worklog/WORKLOG-20261116.md) |
| 2026-11-15 | 9 | `261115.001-261115.010 (9; .003 absent)` | [`WORKLOG-20261115.md`](archive/worklog/WORKLOG-20261115.md) |
| 2026-11-14 | 10 | `261114.001-261114.010` | [`WORKLOG-20261114.md`](archive/worklog/WORKLOG-20261114.md) |
| 2026-11-13 | 16 | `261113.001-261113.016` | [`WORKLOG-20261113.md`](archive/worklog/WORKLOG-20261113.md) |
| 2026-11-12 | 10 | `261112.001-261112.010` | [`WORKLOG-20261112.md`](archive/worklog/WORKLOG-20261112.md) |
| 2026-11-11 | 37 | `261111.001-261111.037` | [`WORKLOG-20261111.md`](archive/worklog/WORKLOG-20261111.md) |
| 2026-11-10 | 14 | `261110.001-261110.014` | [`WORKLOG-20261110.md`](archive/worklog/WORKLOG-20261110.md) |
| 2026-11-09 | 12 | `261109.001-261109.012` | [`WORKLOG-20261109.md`](archive/worklog/WORKLOG-20261109.md) |
| 2026-11-08 | 17 | `261108.001-261108.017` | [`WORKLOG-20261108.md`](archive/worklog/WORKLOG-20261108.md) |
| 2026-11-07 | 14 | `261107.001-261107.014` | [`WORKLOG-20261107.md`](archive/worklog/WORKLOG-20261107.md) |
| 2026-11-06 | 22 | `261106.001-261106.022` | [`WORKLOG-20261106.md`](archive/worklog/WORKLOG-20261106.md) |
| 2026-11-05 | 20 | `261105.001-261105.020` | [`WORKLOG-20261105.md`](archive/worklog/WORKLOG-20261105.md) |
| 2026-11-04 | 8 | `261104.001-261104.008` | [`WORKLOG-20261104.md`](archive/worklog/WORKLOG-20261104.md) |
| 2026-11-03 | 15 | `261103.001-261103.015` | [`WORKLOG-20261103.md`](archive/worklog/WORKLOG-20261103.md) |
| 2026-11-02 | 22 | `261102.001-261102.020` | [`WORKLOG-20261102.md`](archive/worklog/WORKLOG-20261102.md) |
| 2026-11-01 | 20 | `261101.001-261101.021 (20; .006 absent)` | [`WORKLOG-20261101.md`](archive/worklog/WORKLOG-20261101.md) |
| 2026-10-31 | 16 | `261031.001-261031.016` | [`WORKLOG-20261031.md`](archive/worklog/WORKLOG-20261031.md) |
| 2026-10-30 | 9 | `261030.001-261030.009` | [`WORKLOG-20261030.md`](archive/worklog/WORKLOG-20261030.md) |
| 2026-10-29 | 8 | `261029.001-261029.008` | [`WORKLOG-20261029.md`](archive/worklog/WORKLOG-20261029.md) |
| 2026-10-28 | 14 | `261028.001-261028.014` | [`WORKLOG-20261028.md`](archive/worklog/WORKLOG-20261028.md) |
| 2026-10-27 | 11 | `261027.001-261027.011` | [`WORKLOG-20261027.md`](archive/worklog/WORKLOG-20261027.md) |
| 2026-10-26 | 8 | `261026.001-261026.008` | [`WORKLOG-20261026.md`](archive/worklog/WORKLOG-20261026.md) |
| 2026-10-25 | 17 | `261025.001-261025.017` | [`WORKLOG-20261025.md`](archive/worklog/WORKLOG-20261025.md) |
| 2026-10-24 | 12 | `261024.001-261024.012` | [`WORKLOG-20261024.md`](archive/worklog/WORKLOG-20261024.md) |
| 2026-10-23 | 6 | `261023.001-261023.006` | [`WORKLOG-20261023.md`](archive/worklog/WORKLOG-20261023.md) |
| 2026-10-22 | 12 | `261022.001-261022.012` | [`WORKLOG-20261022.md`](archive/worklog/WORKLOG-20261022.md) |
| 2026-10-21 | 16 | `261021.001-261021.016` | [`WORKLOG-20261021.md`](archive/worklog/WORKLOG-20261021.md) |
| 2026-10-20 | 15 | `261020.001-261020.015` | [`WORKLOG-20261020.md`](archive/worklog/WORKLOG-20261020.md) |
| 2026-10-19 | 15 | `261019.001-261019.015` | [`WORKLOG-20261019.md`](archive/worklog/WORKLOG-20261019.md) |
| 2026-10-18 | 10 | `261018.001-261018.010` | [`WORKLOG-20261018.md`](archive/worklog/WORKLOG-20261018.md) |
| 2026-10-17 | 8 | `261017.001-261017.008` | [`WORKLOG-20261017.md`](archive/worklog/WORKLOG-20261017.md) |
| 2026-10-16 | 12 | `261016.001-261016.012` | [`WORKLOG-20261016.md`](archive/worklog/WORKLOG-20261016.md) |
| 2026-10-15 | 6 | `261015.001-261015.006` | [`WORKLOG-20261015.md`](archive/worklog/WORKLOG-20261015.md) |
| 2026-10-14 | 8 | `261014.001-261014.008` | [`WORKLOG-20261014.md`](archive/worklog/WORKLOG-20261014.md) |
| 2026-10-13 | 7 | `261013.001-261013.007` | [`WORKLOG-20261013.md`](archive/worklog/WORKLOG-20261013.md) |
| 2026-10-12 | 7 | `261012.001-261012.007` | [`WORKLOG-20261012.md`](archive/worklog/WORKLOG-20261012.md) |
| 2026-10-11 | 18 | `261011.001-261011.018` | [`WORKLOG-20261011.md`](archive/worklog/WORKLOG-20261011.md) |
| 2026-10-10 | 4 | `261010.001-261010.004` | [`WORKLOG-20261010.md`](archive/worklog/WORKLOG-20261010.md) |
| 2026-10-09 | 3 | `261009.001-261009.003` | [`WORKLOG-20261009.md`](archive/worklog/WORKLOG-20261009.md) |
| 2026-10-08 | 10 | `261008.001-261008.010` | [`WORKLOG-20261008.md`](archive/worklog/WORKLOG-20261008.md) |
| 2026-10-07 | 9 | `261007.001-261007.009` | [`WORKLOG-20261007.md`](archive/worklog/WORKLOG-20261007.md) |
| 2026-10-06 | 7 | `261006.001-261006.007` | [`WORKLOG-20261006.md`](archive/worklog/WORKLOG-20261006.md) |
| 2026-10-05 | 16 | `261005.001-261005.016` | [`WORKLOG-20261005.md`](archive/worklog/WORKLOG-20261005.md) |
| 2026-10-04 | 8 | `261004.001-261004.008` | [`WORKLOG-20261004.md`](archive/worklog/WORKLOG-20261004.md) |
| 2026-10-03 | 2 | `261003.001-261003.002` | [`WORKLOG-20261003.md`](archive/worklog/WORKLOG-20261003.md) |
| 2026-10-02 | 8 | `261002.001-261002.008` | [`WORKLOG-20261002.md`](archive/worklog/WORKLOG-20261002.md) |
| 2026-10-01 | 1 | `261001.001-261001.001` | [`WORKLOG-20261001.md`](archive/worklog/WORKLOG-20261001.md) |
| 2026-09-30 | 3 | `260930.001-260930.003` | [`WORKLOG-20260930.md`](archive/worklog/WORKLOG-20260930.md) |
| 2026-09-29 | 5 | `260929.001-260929.005` | [`WORKLOG-20260929.md`](archive/worklog/WORKLOG-20260929.md) |
| 2026-09-28 | 6 | `260928.001-260928.006` | [`WORKLOG-20260928.md`](archive/worklog/WORKLOG-20260928.md) |
| 2026-09-27 | 6 | `260927.001-260927.006` | [`WORKLOG-20260927.md`](archive/worklog/WORKLOG-20260927.md) |
| 2026-09-26 | 4 | `260926.001-260926.004` | [`WORKLOG-20260926.md`](archive/worklog/WORKLOG-20260926.md) |
| 2026-09-25 | 9 | `260925.001-260925.009` | [`WORKLOG-20260925.md`](archive/worklog/WORKLOG-20260925.md) |
| 2026-09-24 | 1 | `260924.001-260924.001` | [`WORKLOG-20260924.md`](archive/worklog/WORKLOG-20260924.md) |
| 2026-09-22 | 3 | `260922.001-260922.003` | [`WORKLOG-20260922.md`](archive/worklog/WORKLOG-20260922.md) |
| 2026-09-21 | 12 | `260921.001-260921.012` | [`WORKLOG-20260921.md`](archive/worklog/WORKLOG-20260921.md) |
| 2026-09-20 | 2 | `260920.001-260920.002` | [`WORKLOG-20260920.md`](archive/worklog/WORKLOG-20260920.md) |
| 2026-09-19 | 3 | `260919.001-260919.003` | [`WORKLOG-20260919.md`](archive/worklog/WORKLOG-20260919.md) |
| 2026-09-18 | 7 | `260918.001-260918.007` | [`WORKLOG-20260918.md`](archive/worklog/WORKLOG-20260918.md) |
| 2026-09-17 | 2 | `260917.001-260917.002` | [`WORKLOG-20260917.md`](archive/worklog/WORKLOG-20260917.md) |
| 2026-09-16 | 2 | `260916.001-260916.002` | [`WORKLOG-20260916.md`](archive/worklog/WORKLOG-20260916.md) |
| 2026-09-15 | 7 | `260915.001-260915.007` | [`WORKLOG-20260915.md`](archive/worklog/WORKLOG-20260915.md) |
| 2026-09-14 | 2 | `260914.001-260914.002` | [`WORKLOG-20260914.md`](archive/worklog/WORKLOG-20260914.md) |
| 2026-09-13 | 7 | `260913.001-260913.007` | [`WORKLOG-20260913.md`](archive/worklog/WORKLOG-20260913.md) |
| 2026-09-12 | 17 | `260912.001-260912.017` | [`WORKLOG-20260912.md`](archive/worklog/WORKLOG-20260912.md) |
| 2026-09-11 | 11 | `260911.001-260911.011` | [`WORKLOG-20260911.md`](archive/worklog/WORKLOG-20260911.md) |
