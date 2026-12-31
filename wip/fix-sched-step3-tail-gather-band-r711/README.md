# STEP3 Tail-Gather Band-Guard Fix (`wip/fix-sched-step3-tail-gather-band-r711`)

## Base & Fold Target
- **Base release**: `v20-96585a55b-r711` (`a96deb26`, tree `a0ae2727969025a4e8f4adddc2b3b0dce5614ce2`)
- **Branch**: `wip/fix-sched-step3-tail-gather-band-r711` (rebased from `step3/code/1/artifacts/step3_code1_full.patch` on r662)
- **Target fold block** (by last-touch ownership in `patches/`):
  - `ggml/src/ggml-backend.cpp` -> block `0019`
  - `tests/CMakeLists.txt` -> block `0018`
  - `tests/test-sched-step3-gather.cpp` -> new test file (folded with `0018`)

## Summary
Adds the `sched_input_gatherable(sched, split, input, input_cpy)` guard to the STEP3 tail-gather branch inside `ggml_backend_sched_copy_input()` (`ggml/src/ggml-backend.cpp`). Without this check, decode/verify-band declined host-expert updates (e.g. tight `--moe-cache-mib 1024` where device remap declines) bypassed the normal gather predicate and fell into STEP3 device gather, causing severe per-token decode slowdown (~7.5x regression). Above-band prefetch/tail gathers continue to work identically.

## Scope & Switches
- Correctness fix, always active; respects existing `LLAMA_NEMOCHONK_STEP3` and `GGML_SCHED_DEVGATHER` (`0` / default / `force`).
- No new env var or CLI option added.
- Zero hub headers modified (`include/llama.h`, `common/common.h` untouched).
- Zero top-level `DIAGNOSTIC.md` / `ENVIRONMENT.md` edits.
- Host-only C++ change; zero HIP/CUDA device kernels modified.

## Patch Hygiene
- File: `0001-fix-sched-step3-tail-gather-band-r711.patch`
- Size: `17653` bytes
- SHA-256: `6713e6c51131a4f928478ec321ce85f3c98fe809998675745625b73c6bd51810`
- Diffstat: `3 files changed, 418 insertions(+)`
- Format: pure LF (`CR=0`), no BOM, pure ASCII (`non_ascii=0`)
- `git diff --check`: `RC=0`
- Forward/reverse `git apply --check --whitespace=error` on exact `base-r711`: `RC=0` / `RC=0`

## Offline & Compiler Verification
- **Host warning audit (`ggml/src/ggml-backend.cpp`, BASE vs PR)**: `RC=0`, 0 code warnings (+0 new; 1 driver-only `-c` warning from `-fsyntax-only` wrapper on both BASE and PR).
- **Release (`-DNDEBUG`) unit test `test-sched-step3-gather`**:
  - Post-fix (`bins/pr1`): **5/5 PASS (`RC=0`)** (`band-mode1-blocked` 0, `band-mode0-kill-switch` 0, `band-mode2-blocked` 0, `above-band-mode1-tail` 2, `above-band-mode2-tail` 2)
  - Pre-fix falsification (`bins/base/ggml-base.dll`, unpatched `base-r711`): **3/5 FAIL (`RC=1`)** (all three decode/verify-band cases fail; both above-band cases pass)
- **Adjacent scheduler regression (`bins/pr1`)**:
  - `test-sched-nosplit`: **8/8 PASS (`RC=0`)**

## R9700 (`gfx1201`) Real-Silicon Verification on `base-r711`
Configuration: 1x R9700 (`HIP_VISIBLE_DEVICES=0`), `Qwen3.8-Flash-Next GSQ-RCO IQ3_S` + `mtp-Qwen3.8-Flash-Next-Q4_0.gguf`, `MOE_EXPERT_CACHE_MIB=1024`, `MOE_CPU_MISS_POOL=0`, `-ngl 99 -ncmoe 40 -ngld 99 -fa on -t 8 -c 4096 -np 1 -lv 4 --spec-type draft-mtp --spec-draft-n-max 3`, `n_predict=256`, `temperature=0`, `seed=42`, `cache_prompt=false`, read-only copy of pristine heatmap (`ecc16408...`):

| Arm | `ggml-base.dll` SHA-256 | Elapsed (s) | Decode (t/s) | Prompt (t/s) | MTP Accept | Output SHA-256 (1040 chars) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Unpatched `base-r711` | `b9381b3a990de3a3b915e52e46db862932d30b1d36ee913045acd16ee8fa639a` | `453.89` | `0.571` | `3.526` | `183/214` | `af8837e7748dc2fb5e52d7f76310372cfc72805799e2679a68e2da7b7849d803` |
| Patched `PR-1` | `3325dc17d0265b01c1d678bdce425610bc6e19ad37b42176fba736d44ba42795` | `63.64` | `4.314` | `5.534` | `183/214` | `af8837e7748dc2fb5e52d7f76310372cfc72805799e2679a68e2da7b7849d803` |

- **Recovery**: **`7.13x`** wall-time speedup (`453.89s -> 63.64s`), **`7.56x`** decode throughput recovery (`0.571 -> 4.314 t/s`).
- **Parity**: 100% identical greedy output SHA-256 (`af8837e7...`, exact match to historical r662 baseline), identical MTP accept (`183/214`).
- Note: `llama-server` was terminated cleanly via `TerminateProcess` after request completion, so final teardown `report_locked()` lines were not emitted in stderr; performance and unit tests directly prove the guard blocked the decode-band gather path.
