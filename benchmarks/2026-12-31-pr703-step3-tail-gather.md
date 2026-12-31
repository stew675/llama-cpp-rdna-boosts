# PR #703 -- STEP3 tail-gather honors `sched_input_gatherable()` at the decode/verify band (r714, 2026-12-31)

**Submission.** Contributor PR #703 (`@zhq445078388` / `yikuaier`, branch
`wip/fix-sched-step3-tail-gather-band-r711`), one patch against r711 (`0001-fix-sched-step3-tail-gather-band-r711.patch`,
sha256 `6713e6c51131a4f928478ec321ce85f3c98fe809998675745625b73c6bd51810`), 3 files, +418.  The patch adds
the missing `sched_input_gatherable(sched, split, input, input_cpy)` guard to the STEP3 bit-1 tail-gather
branch inside `ggml_backend_sched_copy_input()` (`ggml/src/ggml-backend.cpp`), matching the main device-gather
branch.  A decode/verify-band update decline (e.g. a tight arena on a partial host master) then falls through
to the scheduler copy path instead of letting the device gather take over the routed op and keep the deferred
arena sizing from latching.  Includes a CPU-only mock-backend regression test `test-sched-step3-gather`
(5 cases: three band-blocked arms and two above-band arms through both gather modes).

**Assessment.** Accepted.  The hole is real and the guard is the existing documented predicate: the main gather
branch was already gated, only the STEP3 fallback was not.  No kernel or arithmetic change; the text is
bit-identical.  Polish in the delivery: comments updated in `ggml-backend.cpp`, the regression test added to
the required offline ctest list (`scripts/check-offline-tests.sh`, seven delivery tests), and folded into
existing blocks `0018` (`tests/CMakeLists.txt` + `tests/test-sched-step3-gather.cpp`) and `0019`
(`ggml/src/ggml-backend.cpp`); no new block/env/option/`#define`/TODO/numeric row.

**Contributor's timing table (as submitted; Windows 11, 1x R9700 gfx1201,
Qwen3.8-Flash-Next GSQ-RCO IQ3_S + mtp-Q4_0, `MOE_EXPERT_CACHE_MIB=1024`, `MOE_CPU_MISS_POOL=0`,
`-ngl 99 -ncmoe 40 -ngld 99 -fa on -t 8 -c 4096 -np 1 --spec-type draft-mtp --spec-draft-n-max 3`,
`n_predict=256`, temp 0, seed 42).**

| arm | elapsed (s) | decode (t/s) | prompt (t/s) | MTP accept | output sha256 |
|---|---:|---:|---:|---|---|
| unpatched base r711 | 453.89 | 0.571 | 3.526 | 183/214 | `af8837e7...` |
| patched | 63.64 | 4.314 | 5.534 | 183/214 | `af8837e7...` |

**Independent reproduction here (Linux gfx1201 `soar`, ROCm 10.2, one R9700, release r713 tree vs r714 tree;
Qwen3.8-Flash-Next GSQ-RCO-IQ3_S + `mtp-Qwen3.8-Flash-Next-shared-Q4_K_M`, `MOE_EXPERT_CACHE_MIB=1024`,
`MOE_CPU_MISS_POOL=0`, `-ngl 99 -ncmoe 40 -lme 2 -ngld 99 -fa on -t 8 -c 4096`, `--spec-type draft-mtp
--spec-draft-n-max 3`, `-n 16`, temp 0, seed 42, greedy, `ROCBLAS_USE_HIPBLASLT=0`).**  `-lme 2` gives a
partial pinned master and reproduces the class on Linux: pre-fix `1.4 t/s` (device gather 717 calls, STEP3
tail-gather at `n_tok=2`) against fixed `15.6 t/s` (STEP3 tail-gather absent, `device remap: 123 tables
served`), both `88 chars sha=0cf24a38e3c3` (11x here; the contributor's 7.56x is their Windows shape).  On the
r714 tree the kill-switch arms read the same text: `LLAMA_NEMOCHONK_STEP3=0`, `GGML_SCHED_DEVGATHER=0` and
`GGML_SCHED_DEVGATHER=force` all `88 chars sha=0cf24a38e3c3`.  The new unit test reads 5/5 PASS post-fix and
3/5 FAIL on the r713 tree (all three band cases), `test-sched-nosplit` 8/8 PASS.
