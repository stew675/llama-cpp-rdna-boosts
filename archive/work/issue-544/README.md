# issue #544 - `test-arg-parser` Clang build failure on r540+ (unparenthesized brace-init list in an `assert` macro argument)

**Status: CLOSED (r542, 2026-12-15).** Folded into block `0014`; release `v20-8e821c729-r542`.
Reported by [@DanoPTT](https://github.com/DanoPTT).

## Report

Building `v20-8e821c729-r541` on Linux x86_64 with ROCm 10.2.0 (TheRock) and ROCm Clang 24.0.0 failed on:

```
tests/test-arg-parser.cpp:354:111: error: too many arguments provided to function-like macro invocation
  354 | assert(p.speculative.types == std::vector<common_speculative_type>{COMMON_SPECULATIVE_TYPE_DRAFT_MTP, COMMON_SPECULATIVE_TYPE_NGRAM_MOD});
```

The line came from the r540 issue-#538 fold (block `0014`).  The reporter noted the single-element assertion on
line 347 compiles (no comma), and suggested `std::vector<common_speculative_type>({...})`.

## Reproduction and cause

A C/C++ macro argument list is split on commas at brace depth too: only parentheses group.  The local box's
glibc defines `assert(...)` variadically, so Clang 24 compiled the r541 TU here (and `check-offline-tests.sh`
passed).  A fixture with the non-variadic `#define assert(expr)` form reproduces the exact diagnostic; the
reporter's `/usr/include/assert.h` line 137 defines `assert(expr)`.  The off-host container builds use
`-DLLAMA_BUILD_TESTS=OFF`, so they do not compile test targets and did not hit this class.

## Fix

All three `std::vector<common_speculative_type>{...}` assertions in `tests/test-arg-parser.cpp` now use the
portable `std::vector<common_speculative_type>({...})` form (lines 340, 347, 354), so none relies on the
single-element element count.  The change is test-only (3 lines) and is folded into block `0014`, with a block
message paragraph and the `patches/README.md` amendment.

## Gate added

`scripts/check-macro-brace-init.py`, wired into `scripts/validate-set.sh` as check 12:

* scans the delivery's added C/C++ files whole and the inserted lines of edited files (same scope as
  `check-windows-portability.sh`);
* strips comments, literals and preprocessor lines;
* flags an `assert` / `assert_perror` or ALL-CAPS macro argument whose top-level braced initializer list
  contains a comma (nested-parenthesis calls such as `assert(init_throws({A, B}))` and single-element lists
  without a comma are clean);
* `--self-test` reports the two pre-fix fixture shapes and is clean on the fixed/nested/single-element shapes;
* the r541 tree reports exactly `tests/test-arg-parser.cpp:354`; the r542 tree is clean.

## Verification

* `scripts/check-macro-brace-init.py --self-test` PASS; r541 worktree reports line 354; r542 tree clean.
* Clang 24 compiles the fixed `tests/test-arg-parser.cpp` TU; the non-variadic-assert fixture reproduces the
  pre-fix error.
* `scripts/validate-set.sh` OK on the r542 tree; whole-set `all` build clean; `scripts/check-offline-tests.sh`
  PASS; `scripts/check-shlib-symbols.sh` 16/16.
* Coherence 4B Q8_0 `7e6229b260f6`; canonical `gate-prefill-logits.sh` mean KLD 0.000017 / same-top-p 99.922%; `check-gen-docs.sh` ok; `check-gpu-faults.sh` clean.  Cross-arch `halo`/`fingon` not run: test-only 3-line parenthesization plus static gate, no runtime/kernel change.

Record: `WORKLOG.md` 261215.033/.034; `patches/README.md` 261215.033; `INVARIANTS.md` r542; `CONTRIBUTORS.md`
(issue #544).
