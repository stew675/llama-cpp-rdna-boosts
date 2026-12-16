# PR #541 — resolved: FOLDED into block `0012` at r541

The submission (`wip/fix-win32-sched-compute-split-r540/` in PR #541, `@zhq445078388`) was assessed and
**accepted as submitted (no code correction needed)**, and folded into block `0012` at release
`v20-8e821c729-r541` (tree `e8d93a4c8f2d1f0cb63375c69d9119574b03b2ac`).

| what | where |
|---|---|
| the block note | `patches/README.md` 261215.029 amendment + block `0012` |
| the contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #541, `register`) |
| the engineering facts | `INVARIANTS.md` r541 |

## What was submitted

A one-line fix in `ggml/src/ggml-backend.cpp` inside the `#ifdef _WIN32` CPU-handoff pause block:
`sched->backends[splits[split_id + 1].backend_id]` -> `sched->backends[sched->splits[split_id + 1].backend_id]`.
Block 0019's extraction of `ggml_backend_sched_compute_split()` from `ggml_backend_sched_compute_splits()`
removed the local `splits` array the block-0012 pause code referenced, so the Windows branch failed to compile
from r535 through r540 while Linux compiles the branch out.

## Assessment

The root cause, line, fix and all checkable claims read true: the patch applies with `git am --whitespace=error`
at `v20-8e821c729-r540` and produces the claimed tree `1457bdea9b200fd48694307bdd625413b18a6fa4`; the file has
one changed line inside `#ifdef _WIN32`.  On Linux the full-TU preprocessed token streams (host compile flags,
includes included, `-E -P`) are byte-identical before and after (length 1 887 592, sha256
`cd222fa8e402c7718a4459893706679db422c3f78b6430a50b4b294386f75d48`).  The contributor's Windows build arm is
theirs (Windows 11, ROCm 10.0, 529/529); no Windows host exists in this repo's validation set.

## What the fold did

- **Folded into block `0012`** (the rung that introduced the pause block): the line now reads
  `sched->splits[...]` in `compute_splits`, which stays valid when block 0019 moves the body into
  `compute_split`.  Blocks `0013`-`0300` replayed strictly; closure `11` and block syntax `76` unchanged.
- Docs/credit: `CONTRIBUTORS.md` row, `patches/README.md` amendment + block note, `INVARIANTS.md` r541.

Record: `WORKLOG.md` 261215.029; `patches/README.md` 261215.029; `CONTRIBUTORS.md` (PR #541);
`INVARIANTS.md` r541.
