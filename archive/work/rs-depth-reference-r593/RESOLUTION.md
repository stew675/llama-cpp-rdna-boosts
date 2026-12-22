# RESOLUTION — PR #589 promoted in r597

Promoted with PR #576 as `v20-6a72ead81-r597` (tree `eb8ae20d9c8f22cca5c2b41c119cdf35f778a198`, derived tip `05281540c`), folded by line ownership: the `tests/CMakeLists.txt` comment into block `0000` and the `tests/test-recurrent-state-depth.cpp` changes into block `0016` (the file's last toucher), no block added or renumbered.

- The default is `LLAMA_TEST_RS_EXACT_BAND=all` (same-width reference for every rollback case), so the gate needs no per-arch switch points; `LLAMA_TEST_RS_DEPTHS` sweeps the deep replay depths and Phase D state save/restore, `LLAMA_TEST_RS_ROLLBACKS` selects rollbacks.
- `TODO.md` #491 (the gfx1151 `8,32` reference-band default) is answered by the `all` default and was closed with the maintainer's confirmation (2026-12-22; `WORKLOG.md` 261222.030).
- Validation and release actions: `WORKLOG.md` 261222.028, `INVARIANTS.md` r597.
