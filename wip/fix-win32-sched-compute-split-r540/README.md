# Win32 Build Fix: `sched->splits` Reference in `ggml_backend_sched_compute_split`

- **Target baseline**: `v20-8e821c729-r540` (`9c311237`, canonical tree `6935cc46f6d60f42d039581075101a354f4891d9`, llama.cpp fork point `8e821c729`).
- **Patched tree** (`git am --whitespace=error` verified): `1457bdea9b200fd48694307bdd625413b18a6fa4`.
- **Patch**: `0001-ggml-backend-fix-Win32-splits-ref-in-compute_split.patch` (`1977` bytes, SHA-256 `7dc739dfa3f3f743abb8ac279eaced0b5956f0e9060cbacf92a1232a0a99efec`).
- **Scope**: 1 file, 1 line (`ggml/src/ggml-backend.cpp:4803`, inside `#ifdef _WIN32`; block `0012` / `0019` interaction).
- **Acknowledgements**: Thanks to `@stew675` for maintaining this repository on personal time.

## Root Cause

Block `0019` (r535, two-lane prefill) refactored the split-loop body out of `ggml_backend_sched_compute_splits()` into the helper `ggml_backend_sched_compute_split(ggml_backend_sched_t sched, int split_id, ...)`, where no local `splits` variable exists (only `sched->splits`).

Inside the `#ifdef _WIN32` CPU-handoff pause block (added in block `0012` via PR #518), line 4803 still referenced `splits[split_id + 1].backend_id`, causing a hard compile error on Windows (`r535`–`r540`):

```text
ggml/src/ggml-backend.cpp:4803:83: error: use of undeclared identifier 'splits'; did you mean 'split'?
```

Linux builds are unaffected because the enclosing block is guarded by `#ifdef _WIN32`.

## Fix

Change `sched->backends[splits[split_id + 1].backend_id]` to `sched->backends[sched->splits[split_id + 1].backend_id]` at `ggml/src/ggml-backend.cpp:4803`.

## Verification

- **Windows 11 (26300), ROCm 10.0.3688.0 (clang++ / Ninja, `gfx1201`)**:
  - Clean `v20-8e821c729-r540` tree fails at `ggml/src/ggml-backend.cpp:4803`.
  - With this 1-line fix applied, full build of `llama-cli`, `llama-server`, `test-backend-ops`, `llama-bench`, and `llama-quantize` succeeds (`529/529`, `0` compiler errors).
- **Patch & hygiene gates (against `v20-8e821c729-r540`)**:
  - `git am --whitespace=error`: clean apply, patched tree `1457bdea9b200fd48694307bdd625413b18a6fa4`.
  - `scripts/check-system-headers.py --diff-from r540-official`: `OK` (1 file, 1 inserted line).
  - `scripts/check-windows-portability.sh --diff-from r540-official`: `OK` (1 file, 0 findings).
  - `scripts/check-windows-paths.sh`: `OK`.
- **Linux**: Untested on Linux hardware, but the change is strictly inside `#ifdef _WIN32` (zero preprocessed token-stream change on non-Windows targets).
