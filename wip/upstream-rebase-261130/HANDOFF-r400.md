# HANDOFF — finish the r400 release (single source of truth for the next session)

Written 2026-12-01 at the end of session 12.  Read this top to bottom, then
[`COLD-START.md`](COLD-START.md) §"Where the ladder is right now" for the climb's history, then
[`README.md`](README.md) §0.1 (the direction rule) and [`TRAPS.md`](TRAPS.md) Part 1 + T-44…T-51.
`DECISIONS.md` has **no OPEN entry**: every block decision is settled (D100-D114).

---

## 1. State, verified at this handoff

| item | value |
|---|---|
| `master` in `~/llama.cpp` | `81a22ceb7` — the snapshot tip the ladder reached; pristine, never commit |
| `rebase-261130/carry` | **`de6e56f62`**, tree **`ed8163a38`** — clean, build **13069** green, `check-shlib-symbols.sh` 29/29 |
| `rebase-261130/recut` | 19 commits from `81a22ceb7`, tip `23e2bc0e4`, tree `642e1205b` — **19 files** off the oracle |
| last upstream commit carried | `81a22ceb7` (0 remain) |
| `release.json` / `patches/` | **untouched**, still `v18-d35dc4d9e-r385` (base `d35dc4d9e`, tree `2026bee3d`) |
| delivery repo | branch `rebase-261130`, HEAD `9091f1de`-ish (record commits, **unpushed by design**); `main` = `660e3219` and is fully contained in this branch |
| decisions | D100-D114 closed; **D113 = this release is `v18-81a22ceb7-r400`** (`r386`-`r399` never issued) |

**Done this session (do not redo):** the container arch matrix (issue #404, 15 arches, `README.md`/`CONTAINERS.md`/
`.devops/rdna-rocm.Dockerfile`/`build-containers.sh`); the issue #406 `<stdexcept>` fix in two delivery-added files
`+` an audit; `scripts/check-windows-portability.sh` extended with the `<stdexcept>` clause (self-tested);
`scripts/check-tree-hygiene.sh` (new) wired into `validate-set.sh` as **check 11**; four `gpucore.*.gpu` dumps
(1.78 GB) removed from `carry`; `CONTRIBUTORS.md` row for @Nyshone + `patches/README.md` notes on 0014/0015.

**`validate-set.sh` is RED at this handoff, and that is expected**: the r385 `patches/` still lack the #406 include,
and check 11/the portability gate now say so.  It goes green when the re-cut carries the fix.

---

## 2. What is left: finish the re-cut, then release

### 2.1 The re-cut — 19 files away from the oracle

`wip/upstream-rebase-261130/recut-tools/` holds the working method and its notes (`BLOCK-0000-NOTES.md`):

* `rebuild_chain.py` — rebuilds the 19 commits from the oracle's per-layer states (**state after block N (file F) =
  oracle(F) minus every line blocks N+1..19 add**).  It needs one addition: an explicit **owner table** (file →
  block) instead of "the first block that touches the file", because carry-only content (the `A242` arm) currently
  lands in block `0000` instead of `0001`.
* `set_from_T.py`, `splice2.py`, `regions.py`, `later_lines.py`, `blockidx.json` — the per-region tooling the notes
  describe.

**Decisions already made for the residual 19** (the maintainer, 2026-12-01, D114):

| file(s) | resolution |
|---|---|
| 1845 `ggml/src/ggml-cuda/template-instances/fattn-*` TUs (in the carry tree, in no patch, not in the base) | **block `0004`** (the FA family's layer; `generate_cu_files.py` reproduces them exactly on the carry tree, so they are the current code's intended set and the r385 patch set predates them) |
| `ggml/src/ggml-cuda/mmq-few.cu` — `mmq_few_use_wmma()` (D112) | **block `0007`** (its file's layer) |
| `ggml/src/ggml-cuda/common.cuh` — the `A242` `warp_reduce_sum_impl` three-way arm (D107: kept, unpromoted) | **block `0001`**, not `0000` — the owner table enforces it |
| `ggml/src/ggml-cuda/fusion.cu`, `fusion.cuh` | the **deletion** must take at block `0011` (T-45); the rebuild left them present |
| `ggml/src/ggml-cuda/gated_delta_net_chunked_bf16_gfx11.cu`, `ggml-cuda-moe-cache-hooks.cu` | one line each: the carry-only content's block, taken from the oracle |
| `ggml/src/ggml-musa/CMakeLists.txt`, `scripts/hip/gcn-cdna-metrics.py` | carry-only content (the `A262` `IGNORED_VGPR` union is 22 lines): place in the block that owns the file |
| 13 × `template-instances/fattn-tile-instance-f16-f16-dkq*.cu` | **must not be created**: stale r385 generator output, absent from the oracle and from every patch |

**Then, in this order:**

1. Tree oracle: `git rev-parse recut^{tree}` **must equal `ed8163a38`**.
2. **The split-definition repair** (found this session, `TRAPS.md` T-2's class): in `ggml/src/ggml.c`, block `0000`
   adds the **body** of `ggml_flash_attn_ext_add_kq_derived` and block `0007` adds its **signature line**, so the
   r385 block-`0000` tree is not a compilable TU.  Move the whole function (signature + body + comment) into
   **`0007`**; the final tree does not change.  (`git rebase -i` on the 19 commits; verify the tree hash after.)
3. `python3 scripts/check-block-closure.py` → **0** (the ratchet: it must not grow).
4. `scripts/make-patches.sh` → `scripts/make-release.sh` (base `81a22ceb7`, release `v18-81a22ceb7-r400`) →
   `scripts/validate-set.sh` green, including check 11 (`check-tree-hygiene.sh`) and the `<stdexcept>` clause.
5. `scripts/check-rung-file-sets.py` on the whole set, plus `--rung NNNN` per block if any block shrank; new
   `patches/FILE-SET-RETIREMENTS.tsv` rows for this transition (the carried rows stay: the 261 old per-(head,type)
   instance names, upstream's 21 typed f16-f16 mma files, the retired `GGML_SCHED_EVENTS`, the 512-head
   build-order hoist).
6. **Re-cut both optional artifacts** onto the new release tree (`optional/0100-two-lane-prefill`,
   `optional/0101-mixed-kv`): they apply on the r385 tree but **not** on the carry tree.  Then
   `scripts/gate-optional-build.sh` (gate 47) green.
7. Docs: `patches/README.md` (the 0300 refresh note is in; add the instance-set note for 0004), `MANIFESTS.md` /
   `BASELINE.md` current-state headers, `INVARIANTS.md` (the `PER_DEVICE` boundary measurement, the "0300's arch gate
   relaxes exactly the amax row" fact), `README.md` consumer section for r400 (the user asked for real release notes:
   "a major restructure (r383) plus a huge rebase against many upstream changes — r400 is the symbolic break"),
   `WORKLOG.md` entry, `TODO.md` (close what the re-cut closes; `#410` stays open by decision).

### 2.2 The MTP arm checks (the maintainer: **before releasing**)

`benchmarks/mtp-adaptive-methodology.md` — **Protocol A, the four-axis gate, `-n 3000` (floor `-n 2000`)**:

```sh
# per axis: reasoning | prose | code | recall
#   axis=reasoning -> --reasoning on,  the others -> --reasoning off
#   prompt: prompts/reasoning.txt | prose-rdna-boosts.txt | code-python.txt | recall.txt
HIP_VISIBLE_DEVICES=0,1,2 <build>/bin/llama-cli --model <27B-Q8_0 or 35B-A3B-Q8_0> --fit false \
  --top-k 20 --threads 8 --parallel 1 --top-p 0.95 --min-p 0.001 --predict 3000 --load-mode mlock \
  --cache-ram 16384 --ctx-size 102400 --flash-attn auto --temperature 0.0 --batch-size 1024 \
  --ubatch-size 1024 --n-gpu-layers all --cache-type-k bf16 --cache-type-v bf16 --ctx-checkpoints 64 \
  --reasoning-budget 65536 --reasoning-preserve --repeat-penalty 1.0 --presence-penalty 1.5 \
  --seed 42 --single-turn --reasoning $REA --spec-type draft-mtp --prompt "$(cat prompts/<axis>.txt)"
# then the same with --spec-type none, and (r319) the whole protocol again on 3 devices -sm tensor on BOTH
# cache types (bf16 and q8_0).
```

Pass criteria (`mtp-adaptive-methodology.md` §"Gate rules"): `-lv 4`'s `draft acceptance` / `acc per pos` healthy on
prose (**≥ ~0.45 at pos 1**; a collapse to 0.0 = verify/logit divergence, not tuning); `draft-mtp` Generation t/s
**≥** `none` on the same build for every axis; text purity as the protocol defines it.  Also owed alongside (the
r319 rule): `scripts/gate-spec-purity.sh` (q8_0 **and** bf16 manifests + its `--control`), and rule-5
`llama-batched-bench -npl 1,4,8`.  Record `-n` with every number and put the table in `benchmarks/` + the WORKLOG.

### 2.3 The rest of the H2 release ladder (`MANIFESTS.md` → Release gates)

Whole-set `all` build at the re-cut tip; the four coherence text arms
(`1c5d32ac537d` 4B 1 GPU `-sm layer`, `1c5d32ac537d` 4B 3 GPU `-sm tensor`, `9d322259ff60` 27B UD-Q4_K_XL 2 GPU,
`627b2ebd7792` 35B-A3B `-ncmoe 24` 2 GPU **and** 3 GPU `-sm tensor`, flint `8ec5510e801e` on `-sm layer` /
`-sm relaxed-tensor`); `gate-prefill-logits.sh` (`-0.000000` / 100 %); the op matrix on **one** device with `-j 8`
(`FLASH_ATTN_EXT` 7721, `MUL_MAT` 2876, `MUL_MAT_ID` 1097); `check-shlib-symbols.sh` 29/29; `check-gpu-faults.sh`;
`check-gen-docs.sh`; `check-offline-tests.sh` (gate 49); `check-windows-paths.sh` / `check-windows-portability.sh`
(with `--diff-from <the new base>` so the window is the delivery's delta, not upstream's); `check-credit.sh`;
`check-tree-hygiene.sh`; `preserve.py` PASS; `T-50`'s symbol check (`nm -D` must NOT find
`..._tile_shall_use_sparse`).

### 2.4 Tag, push, images, `main`

1. Commit the re-cut in the delivery repo (patches + release.json + docs) and **report the findings to the maintainer
   before the commit, the tag and the push** (AGENTS.md; the user has said the cut is authorised but the findings
   report still comes first).
2. Tag **`v18-81a22ceb7-r400`** and push the delivery repo (`main` included: merge `rebase-261130` into `main`, push
   both).  `release.yml` publishes the assets.
3. **`scripts/fork-refresh.sh --build --gates --push`** — personal fork only; then prove it:
   `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` must equal `release.json.tip`.
4. Container images: the `radiance` worker picks the tag up (`scripts/container-watch.sh`) and runs the tag's own
   `build-containers.sh --push --prune` — **never build the full two-line image set on the primary box**.  Afterwards
   run `scripts/build-containers.sh --verify-only` (a push's exit status is not proof, issue #364), and check the log
   line prints the **15-arch** matrix.

**Never:** push upstream, force-push, tag before the gates, hand-edit a patch or a generated instance file, leave a
half-resolved merge, or `git add -A` after a GPU fault without reading `git status` (T-12 — that is how the gpucore
dumps shipped into the carry tree).
