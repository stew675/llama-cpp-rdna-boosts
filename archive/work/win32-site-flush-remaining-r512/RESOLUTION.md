# PR #504 — resolved: PROMOTED into block `0016` at r522

The submission (`wip/win32-site-flush-remaining-r512/` in PR #504, `@zhq445078388`) was assessed and
**accepted as submitted (no code correction needed)**, and folded into block `0016` at release
`v19-8e821c729-r522` (`tree 4fd669ffb13828ffcdc0a1e661b9409ea3747f0d`, `tip 4e0edbed6`).

| what | where |
|---|---|
| the block note | `patches/README.md` 261214.017 amendment + block `0016` |
| the variable documentation | `DIAGNOSTIC.md` §6 (`GGML_CUDA_WIN32_SITE_FLUSH`) |
| the contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #504, `register`) |
| the engineering facts | `INVARIANTS.md` r522 |
| the optional re-cut | `optional/two-lane-prefill/README.md` |

## What was submitted

A single-file `_WIN32 && GGML_USE_HIP`-only change against r512 (`ggml/src/ggml-cuda/ggml-cuda.cu`,
`+63/-0`, 18 hunks / **19 hook sites** across **14 functions**), hooking the blocking sites the r484 review
(comment #7629407754) listed as still unhooked: `buffer_init_tensor`'s padded memset,
`async_input_arm_locked`'s ring allocation, `buffer_cpy_tensor`'s and `buffer_cpy_tensor_n`'s
synchronizations, the KV stage grow / mirror fill / ring resize / mirror refresh, `kv_region_init_tensor`,
`kv_region_dev_stage`, the three `rows_from_host` synchronizations, `ggml_cuda_host_malloc`,
`set_tensor_2d_async`'s splice-ring growth and event wait, and the pre-capture entry immediately before
`ggml_cuda_lock_counter.fetch_add(1)` (where the wrapper's capture guard is still false, so it drains the
comm domains before `kv_stage_capture_begin` and `graphInstantiate`).  The heuristic
`GGML_CUDA_AR_WIN32_FLUSH` stays default on as the additive backstop and `ggml_cuda_win32_flush_active_comm`
keeps its capture guard in the wrapper.

## Assessment

Every checkable claim reads true, with two wording corrections recorded below:

- **Base and result trees.**  Applying the submission to the claimed r512 tree
  `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2` produces `6d34eed7d9156c13ccd46b9496d7d2b44fd4dacf`
  exactly, `+63/-0`, single file, LF-only, sha256
  `902963e6276201f0add404da5aed4ec51d7e9097910a58817c9dfd6e487b68d1`, and it applies cleanly with exact
  context at the r521 block-`0016` rung (`ggml-cuda.cu` is byte-identical from block `0016` through
  `0300`).
- **Scope.**  Every added line is inside `#if defined(_WIN32) && defined(GGML_USE_HIP)`.  On Linux the
  full preprocessed token streams are byte-identical before and after in both passes with the source path
  and diagnostic line numbers pinned (host `27713c8ee26b9b9f9131b299fd4fafe2781448b7b0700f92b8173472471322cf`
  / device `c578b5a53ea4854d4a250272663d600e8213fc556e2503019c6ab062e137d374`; 6 591 028 / 6 591 924
  bytes), the raw difference being only the diagnostic path strings.  The Windows-target parse
  (`clang -D_WIN32 -U__linux__ -fms-extensions -fdeclspec -fsyntax-only`) reads the same 2 errors and 695
  warnings before and after (the pre-existing `_putenv_s` at :713 and shifted :9132, and pre-existing
  format/nodiscard warnings), with **no diagnostic at any added line**.
- **The `3-arch compile` claim does not exercise the branch on Linux.**  gfx1201 whole-set build is clean;
  single-TU cross-compiles of `ggml-cuda.cu` for gfx1100 and gfx1151 are `rc=0` with the same 5 pre-existing
  warning locations (no new warning).  The Linux record is neutrality plus that the Windows branch parses;
  the behavioural evidence remains the contributor's.
- **Two wording corrections (documentation only, no code change):**
  1. the body/README says `18 hooks across 14 functions`; the patch has **18 hunks** carrying **19 hook
     sites** across 14 functions (one hunk in `ggml_backend_cuda_set_tensor_2d_async` carries two sites);
  2. "the remaining mid-run host-blocking sites" is the r484 list's set, not a proof of exhaustiveness: a
     `ggml_cuda_pin_chunk` `cudaMallocHost` on the staged `rows_from_host` path can still precede a flush,
     and teardown/diagnostic helpers remain unhooked.  That is why both the site flush and the heuristic
     stay default on and no retirement is claimed.

## What the fold did

- **Folded into block `0016`** (the r484 rung owning the blocking-site flush engine and its first 26
  hooks); blocks `0017`/`0018`/`0300` replayed strictly and the folded tip tree equals "r521 tip with the
  rebased submission applied" (`4fd669ff...`).  The submission patch body is unchanged; the block message
  gains an r522 paragraph.
- **Optional `0100` re-cut** on the new default tree: its own diff is unchanged (it patches
  `ggml-cuda.cu` far from the new hook sites) and only the exported commit id, the `index` lines and the
  sha256 move: sha256 `cf5b89e0e6c9b25c376e2f55bc458aa38f6c2305cee984de1415fa215e361909`, applied tree
  alone (also cumulative, one artifact) `cd53a4234606416911cbacc626529fee7b412930`, strict `git am`.
- **Docs/credit:** `DIAGNOSTIC.md` §6 updated with the new site groups and the residual caveat;
  contributor register row and the archived campaign are added.

## Verified here (gfx1201, ROCm 10.2, tree `4fd669ffb138`)

* `scripts/validate-set.sh` **OK**: strict apply at base and tree equality, optional strict apply/tree,
  rung reconciliation **0 unexplained / 0 new** vs r521, closure **11** = baseline, block syntax **76** =
  baseline, credit 0 debt (135 rows), Windows portability (1375 files + inserted lines) clean, system-header
  closure and tree hygiene OK.
* Whole-set `all` build clean; `check-shlib-symbols.sh` **16/16**; `check-gen-docs.sh` ok;
  `check-windows-paths.sh` safe (6273 paths); `build-containers.sh --check-module --force` covers all 11
  image arches (`gfx1030`..`gfx1201`); `check-gpu-faults.sh --since "30 minutes ago"` clean.
* Coherence `111 chars sha=7e6229b260f6` == r521; canonical `gate-prefill-logits.sh` mean KLD
  **0.000000 / same-top-p 100.000 %**.
* `gate-optional-build.sh` (gate 47) **PASS** on optional tree
  `cd53a4234606416911cbacc626529fee7b412930` (`all` target, 16/16 shlibs).
* Gate evidence recorded on trees `4fd669ff...` and `cd53a423...`.

## What remains the contributor's

The Windows live verification is theirs (Windows 11, 2x R9700, `Qwen4-35B-A3B Q4_K_M + MTP Q8_0`,
`-c 8192 -n 256`): census `19269 (alloc=102, sync=19167)` -> `19622 (alloc=111, sync=19511)` (`+9 alloc`,
`+344 sync`, non-vacuous), `SITE=1, HEUR=0` graphs reused `100`, pp `2150.4` / tg `127.9` t/s, zero stalls,
clean no-log greedy `060f9186146dd16d` byte-identical to r512, and the 3-arch compile.  No Windows host
exists in this repo's validation set; the Linux record here is neutrality and the Windows-target parse.

Record: `WORKLOG.md` 261214.017; `patches/README.md` (261214.017 amendment + block `0016`); `DIAGNOSTIC.md`
§6; `CONTRIBUTORS.md` (PR #504); `INVARIANTS.md` r522; `optional/two-lane-prefill/README.md`.
