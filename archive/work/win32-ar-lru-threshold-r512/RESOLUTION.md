# PR #503 — resolved: PROMOTED into block `0002` at r521

The submission (`wip/win32-ar-lru-threshold-r512/` in PR #503, `@zhq445078388`) was assessed and **accepted as
submitted (no code correction needed)**, and folded into block `0002` at release `v19-8e821c729-r521`
(`tree b626ca2b2ebd68cba05c70a61b5a12ed2aba2c4d`, `tip 347704a17`).

| what | where |
|---|---|
| the block note | `patches/README.md` 261214.015 amendment + block `0002` |
| the variable documentation | `DIAGNOSTIC.md` §6 (`GGML_CUDA_AR_WIN32_FLUSH`) |
| the contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #503, `register`) |
| the engineering facts | `INVARIANTS.md` r521 |
| the optional re-cut | `optional/two-lane-prefill/README.md` |

## What was submitted

A single-file, `#ifdef _WIN32`-only change against r512 (`ggml/src/ggml-cuda/allreduce-hip.cu`, `+49/-23`):

1. the 16-slot small-shape warmup table gains `last_use`, evicts the least-recently-used slot when full, and
   reports evictions in the `-lv 4` teardown census as `LRU eviction(s)` (instead of leaving untracked shapes on
   flush-every-call);
2. the hardcoded `65536`-element small-shape threshold becomes `call_bytes <= p->win32_small_bytes`, where
   `win32_small_bytes = p->buf_bytes / 4` (`256 KiB` at the default `GGML_CUDA_AR_MAX_BYTES = 1 MiB`), the same
   cutoff on F32 activations and scaling across F16/BF16 and staging sizes.

## Assessment

Every checkable claim reads true:

- **Base and result trees.**  Base `v19-8e821c729-r512` canonical tree `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2`;
  applying the patch to that tree produces `1d6a6c9ad08ba52aea79712a7ee14687f3d7bac3` exactly, as claimed.
- **Artifact.**  Single file, `+49/-23`, LF-only, sha256
  `93b1cf77720888ad321a0637f06ab065941d47365ac76a824a0624e4fbd17520`, `git apply --check --whitespace=error`
  passes, and `allreduce-hip.cu` is byte-identical from r512 through r520 (sha256
  `26fcf76654b62320be45401d785f830cf90960b449c9268d7f6d43324c69da65`), so it applies zero-offset at r520.
- **Scope.**  All five hunks are inside `#ifdef _WIN32`; on Linux the TU's full preprocessed token streams are
  byte-identical before and after in both passes once the assert/error line numbers (`__LINE__`) are pinned
  (host `bfd255522cdfb0c69a94a891a88951329a5bf76715523fdaaa568ed875a6387d`, 4 215 218 bytes; device
  `343ef997dc8cd1d915e4fdd7a10ae6e80c12190c654310f51a37e94a0b82c708`, 4 216 114 bytes).  The raw preprocessed
  difference is only the `__LINE__` integers in `ggml_abort`/`ggml_cuda_error` diagnostics.
- **Windows branch parses.**  `clang -D_WIN32 -U__linux__ -fsyntax-only` with the build's compile flags and the
  `_WIN32` stream present reads **0 diagnostics from this file** (`rc=0`).
- **Mechanics.**  The LRU stamp (`win32_flush_seen + 1`) is monotonic per AR call; the eviction scan picks the
  minimum `last_use` over all 16 populated slots; a newly inserted/evicted shape restarts its 256-call warmup and
  flushes; `win32_small_bytes` is set from `buf_bytes` after it is assigned in init.  The F32 cutoff equivalence
  holds: `65536 * 4 B = 262 144 B = 1 MiB / 4`.  For F16/BF16 the byte threshold is the intended widening
  (`131 072` elements at 2 B), not a mismatch.

Two claims are imprecise rather than wrong, and the record corrects them:

- The submission's **“3-arch compile”** does not exercise the changed lines on a Linux host — the branch compiles
  out there.  This repo's evidence for an `_WIN32`-only change is the preprocessor neutrality proof plus the
  Windows-target parse above (r479's instrument); if the contributor's 3-arch compile was on Windows with those
  targets it is theirs and not reproduced here.
- The LRU removes the *permanent* flush-every-call degradation for recurring shapes, but under more than 16
  **simultaneously** cycling distinct small shapes a miss still re-enters the 256-call warmup and flushes that
  call.  That is the safe direction and the census makes it visible.

The contributor's Windows arms remain theirs (Windows 11, 2x R9700, `Qwen4-35B-A3B Q4_K_M + MTP Q8_0`,
`-c 8192 -n 256`, graphs active): flush counts `497/8481` main + `421/719` draft identical to r512, 4 small shapes
tracked, `0 LRU eviction(s)`, clean no-log greedy `060f9186146dd16d` byte-identical to r512.

## What the fold did

- **Folded into block `0002`** (the rung owning the r466/r479 AR code in `allreduce-hip.cu`); blocks `0003`-`0300`
  replayed cleanly.  The patch body is the submission's code unchanged; the block message gains an r521 paragraph.
- **Linux neutrality and Windows parse** proved here as above.
- **Optional `0100` re-cut** on the new default tree: its own diff is unchanged and only the exported commit id,
  the `index` lines and the sha256 move: sha256 `4e61a7ba497ffd521e4a3960a528f956bc53fdd4ab833cf8c14bfcfc51d9d4c1`,
  applied tree alone on the new default tree `65f72b4839cce74659dc9ea10c2550317b8f269f` (also the cumulative tree,
  one artifact), `git am` STRICT; `gate-optional-build.sh` (gate 47) PASSes on that tree.
- **Docs/credit:** `DIAGNOSTIC.md` §6 updated for the byte threshold, LRU and census suffix; the contributor
  register row and the archived campaign are added.

## Verified here (gfx1201, ROCm 10.2, tree `b626ca2b2ebd`)

* `scripts/validate-set.sh` **OK**: strict apply at base and tree equality, optional strict apply/tree, rung
  reconciliation **0 unexplained / 0 new** vs r520, closure **11** = baseline, block syntax **76** = baseline,
  credit **0 debt** (135 rows), Windows portability 1375 files + inserted lines clean, system-header closure and
  tree hygiene OK.
* Whole-set `all` build clean; `check-shlib-symbols.sh` **16/16**; `check-gen-docs.sh` ok;
  `check-windows-paths.sh` safe (6270 paths); `build-containers.sh --check-module` covers all 11 image arches.
* Coherence `111 chars sha=7e6229b260f6` == r520; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**;
  `gate-optional-build.sh` (gate 47) **PASS** on optional tree `65f72b4839cce74659dc9ea10c2550317b8f269f`
  (`all` target, 16/16 shlibs); `check-gpu-faults.sh` clean.

Record: `WORKLOG.md` 261214.015; `patches/README.md` (261214.015 amendment + block `0002`); `DIAGNOSTIC.md` §6;
`CONTRIBUTORS.md` (PR #503); `INVARIANTS.md` r521; `optional/two-lane-prefill/README.md`.
