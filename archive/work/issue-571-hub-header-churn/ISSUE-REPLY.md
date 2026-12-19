Fixed in release `v20-c4b6890f8-r571` (fork `rdna-boosts` tip `1d1f91b7e`).

What changed:
- Moved the 25 delivery-only function declarations out of `ggml/include/ggml.h` into four narrow headers that `ggml.h` does not include: `ggml-meta.h`, `ggml-ext.h`, `ggml-hc.h`, `ggml-qsa.h`. Call sites include only what they use; all four ship in `GGML_PUBLIC_HEADERS`. `ggml.h` retains only the `GGML_MAX_SRC`/`GGML_FA_EXT_SRC_*` macros, the `GGML_OP_*` enum slots, and the GDN declaration wording.
- Added `scripts/check-hub-header-churn.py` as validate-set check 13. It reconstructs the hub headers from the previous release tag and the working patch set on `release.json.base`, compares comment-stripped, whitespace-normalized token streams, and fails a comment/whitespace-only change. Real code changes are reported; `--strict` fails any change.
- Removed all delivery-caused compile warnings from a clean no-cache build (0 compiler warnings; only 13 `ld.lld` loop-unroll device notices remain): missing appended interface fields in Meta/CPU/RPC initializers and test fixtures, the deprecated bias predicate in `fattn-tile.cu`, unchecked `cudaMemGetInfo`, literal `%%` in the all-reduce INFO line, the duplicate `static` in `fusion-predicates.cuh`, unused size constants in the expert-store files, the KV warning format argument count, unused locals in the second decode path, and the deprecated batch API in `test-mtp-draft-vocab.cpp`.

Measured fan-out on this box with `rebuild-matrix.sh` (`ggml-hip` target, gfx1201):
- `ggml.h` before: 259 objects (100 FA instances).
- After the split: `ggml-meta.h` 1, `ggml-ext.h` 2, `ggml-hc.h` 1, `ggml-qsa.h` 1 object, plus their caller TUs. A recut changing one of those declarations no longer invalidates the whole tree.

Verification: clean no-cache `all` build rc 0 with 0 compiler warnings; `validate-set.sh` PASS (strict 21/21, closure 0, syntax 66 <= 76, four rung rows explained); canonical prefill-logit gate PASS 0.000017 / 99.922 %; coherence gate unchanged; `check-offline-tests.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; GPU journal clean.

Thanks for the detailed rebuild measurement and the three-part proposal; it made the fix straightforward.
