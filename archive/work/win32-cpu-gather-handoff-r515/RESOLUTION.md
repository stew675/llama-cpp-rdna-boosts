# PR #518 — resolved: PROMOTED into block `0012` at r519

The submission (`wip/win32-cpu-gather-handoff-r515/` in PR #518, `@zhq445078388`) was assessed and **accepted as
submitted (no code corrections needed)**, and folded into block `0012` at release `v19-8e821c729-r519`
(`tree 8d5356723bfed15a35cb0148486a1fa8856c2ce6`, `tip bf8ab1b20`).

| what | where |
|---|---|
| the block note | `patches/README.md` 261214.011 amendment + block `0012` |
| the variable documentation | `ENVIRONMENT.md` §5 (`GGML_CPU_GATHER_THREADS`) and `DIAGNOSTIC.md` §5 (`GGML_SCHED_PAUSE_CPU_SPLIT`) |
| the contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #518, `register`) |
| the engineering facts | `INVARIANTS.md` r519 |

## What was submitted

A three-file, `#ifdef _WIN32`-guarded change against r515 (137 added lines, no deletions):

1. `ggml/src/ggml-cpu/ggml-cpu.cpp`: caps pure-gather CPU splits (`GET_ROWS`/empty ops only, total `> 16 MiB`) with
   `GGML_CPU_GATHER_THREADS` (default `min(4, max(1, hardware_concurrency()/2))`, `0` = uncapped), independently of
   `GGML_CPU_MOE_OFFLOAD_THREADS`, logs one INFO line when the cap engages, and exports
   `ggml_backend_cpu_pause_threadpool` through the CPU backend's proc address table.
2. `ggml/src/ggml-cpu/ggml-cpu.c`: secondary workers spin in the poll loop only if they participated in the previous
   graph (`was_active`); a `n_threads == 1 && threadpool->pause` graph bypasses waking the N-1 paused workers while
   still applying `threadpool->prio` and `workers[0].cpumask`.
3. `ggml/src/ggml-backend.cpp`: pauses the CPU threadpool at a CPU -> non-CPU split handoff in
   `ggml_backend_sched_compute_splits()`, after the `if (!sched->callback_eval) ... else ...` block so both compute
   paths are covered; gated by cached `GGML_ENV_STR("GGML_SCHED_PAUSE_CPU_SPLIT")` (default on, `=0` disables).

## What the fold did

- **Retargeted to r518.**  The submission named r515 (`392cda2c`); its patch applies cleanly at the r518 tree
  (`cefc98cedebd`) with zero offset in the three files (none changed between r515 and r518), and the delivery folded
  it at the r518 base/tree into block `0012`.  Block `0012` is the rung that already owns the `ggml_backend_cpu_graph_n_threads()`
  `max_bytes` threshold and the scheduler's `compute_splits` seam; keeping the proc export and its caller in one rung
  leaves closure and block syntax unchanged and adds no new file to any block.
- **Linux neutrality proved here** (stronger than the submission's masked-include check): full-TU preprocessed token
  streams with all includes and `__LINE__`/`__FILE__` pinned, before/after, are byte-identical for all three TUs:
  `ggml-backend.cpp` sha256 `4b7c9a0ee257c6fa`, `ggml-cpu.c` `14a8809ab5e37828`, `ggml-cpu.cpp`
  `840b981b990be859` (1 859 688 / 2 348 116 / 3 128 965 bytes).
- **Windows branch parses** with `clang --target=x86_64-w64-windows-gnu -fsyntax-only` (mingw-w64 headers, C++17 /
  C11): 0 errors, 0 new warnings against the same check on r518, and the `_WIN32` blocks are present in the
  Windows-target preprocessed stream.
- **Optional `0100` re-cut** on the new default tree: its `ggml-backend.cpp` hunk context moves beside the inserted
  pause block, so it was re-applied with `git am -3` (auto-merge clean, own diff unchanged); strict `git am` on the new
  default tree, sha256 `e03cc15b28ee34abd7f9779b8ce2a60c45e0a16196d225f2e93b163245df5277`, tree `a75ea94962fdbd3ea005f63efd4ea348385e4f3a`.
- **Docs/credit:** the two new variables are catalogued in `ENVIRONMENT.md` §5 and `DIAGNOSTIC.md` §5; the contributor
  register row and the archived campaign are added.

## What remains the contributor's

The Windows arms are theirs (Windows 11 24C/24T hybrid, 2x R9700, Clang 23 / ROCm): non-vacuous `> 16 MiB` census on
Qwen3.8-27B (`83 902 464 bytes > 16 777 216`, `4 of 24 threads`) and Qwen4-35B-A3B (`33 570 816 bytes`), decoupling
with `GGML_CPU_MOE_OFFLOAD_THREADS=0`, KLD vs unmodified r515 (`Mean KLD -0.000000 ± 0.000000`, `Same top p 100.000 %`,
max KLD `0.000048`), exact greedy parity with `--prio 2 --cpu-mask 0xFF --cpu-strict 1`, and the warm interleaved
speed/jitter tables.  Nothing on this Linux box compiles the change; a Linux gate is coverage of nothing for it.

Record: `WORKLOG.md` 261214.011; `patches/README.md` (261214.011 + block `0012`); `ENVIRONMENT.md` §5;
`DIAGNOSTIC.md` §5; `CONTRIBUTORS.md` (PR #518); `INVARIANTS.md` r519.
