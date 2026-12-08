# gguf-header-cache-revalidate — a cached GGUF header must be validated against the repository commit it came from

**Status:** cut against **`8e821c729`** (`git apply --check` clean there, and against the r452 delivery tree, whose
`tests/gguf-model-data.cpp` is byte-identical to that commit's).  **Built and run** on the r452 tree in a CPU-only
test build; the arms below are measured.  **NOT in the delivery:** the delivery's own answer to the same defect is
in its gate (`scripts/check-offline-tests.sh` retries a fetch-based test against an empty cache), so applying this
on top of the delivery is harmless but unnecessary — it is filed here because vanilla upstream has the same drift.

## What it is

`tests/gguf-model-data.cpp` is the fetch layer every metadata-driven test uses (`test-quant-type-selection`,
`test-gguf-model-data`, `test-export-graph-ops`).  It downloads a GGUF file's *header* to
`$LLAMA_CACHE/gguf-headers/<repo>--<file>.partial` and then, in `fetch_or_cached()`, reuses that file **for ever**:

```cpp
if (std::filesystem::exists(cache_path) && read_file(cache_path, cached)) {
    auto result = gguf_parse_meta(cached);
    if (result.has_value()) { return result; }        // no revalidation, no expiry, no size check
}
```

A model repository can be re-uploaded with a **different tensor list**, and the header is what the caller builds its
mock model from.  When that happens, a machine whose cache predates the re-upload compares the OLD model against the
NEW expectations, and the failure reads exactly like a code defect.  This is not hypothetical: `ggml-org/
Qwen3.6-27B-GGUF` was re-uploaded with the **fused** `attn_qkv_gate` / `ssm_beta_alpha` weights, upstream
regenerated `tests/snapshots/qwen3.6-27b.schema` for them (`a8f8294c4`, 2026-11-23), and every box whose
`gguf-headers` cache was older reported

```
  FAIL  blk.57.attn_qkv.weight   MXFP4_MOE  expected mxfp4, got q8_0
  FAIL  [MXFP4_MOE] override count mismatch: listed 402, matched 306
  FAIL  Qwen3.6-27B: 13/33 ftype sections passed
```

for five weeks.  It looked like a quantization-dispatch bug (it was tracked as one, and the wrong theory cost a
session: "the policy over-applies an override").  Clearing the one stale file made the same binary read `33/33`.

The fix records the repository commit id beside the cached header and only reuses the header when it still matches
the repository's current commit.  The id comes from the **HF API response `detect_gguf_filename()` already fetches**
(`j["sha"]`), so revalidation costs **no extra request** — no HEAD, no ETag, no extra round trip.  When the API
response carries no `sha` (or the field is absent), the cache behaves exactly as it does today, so a network oddity
cannot turn a test into a failure.

## What it changes

| file | change |
|---|---|
| `tests/gguf-model-data.cpp` | `detect_gguf_filename()` gains an optional `std::string * repo_commit` out-parameter filled from the API's `sha`; `fetch_or_cached()` / `fetch_and_parse()` take that commit and read/write a `<cache>.commit` sidecar; a mismatch refreshes the header once and names both commits on stderr |

No API change to the header (`tests/gguf-model-data.h` is untouched), no new dependency, and no behaviour change for
a cache that is already current.

## Validation (r452 tree, CPU-only test build, gfx1201 box)

* **Builds**: `cmake --build build-tests-cpu --target test-quant-type-selection test-gguf-model-data` clean.
* **Migration arm** (the first run after applying it: 14 cached headers with no sidecar) refetches each header once,
  writes the sidecar, and both tests pass — `test-gguf-model-data` `=== ALL TESTS PASSED ===` and
  `test-quant-type-selection` **`11/11 models passed`**.
* **Invalidation arm** (the arm that matters): with the Qwen3.6-27B sidecar overwritten with a bogus commit,
  `test-quant-type-selection` prints
  `gguf_fetch: Qwen3.6-27B-Q8_0.gguf changed upstream (deadbeef… -> 2a220fd6…), refreshing the cached header`,
  refetches, and reads **`Qwen3.6-27B: 33/33 ftype sections passed` / `11/11 models passed`** on the same binary
  that reads `13/33` with the stale header.
* **No-op arm**: a second run with the sidecars current makes no HTTP request for a byte-identical header (the only
  request is the HF *API* call `detect_gguf_filename()` already made before this change).

**What was NOT validated.**  Nothing is owed for the mechanism, but it has not been run on an *unadulterated*
upstream checkout: the tree it was measured on is the delivery's, and the delivery does not patch this file, so the
file under test IS `8e821c729`'s — that is the whole claim, and a reviewer should still re-run the invalidation arm
on a clean upstream clone before filing.

## Why upstream cares

The failure mode is a **silent wrong fixture**, not an error: the test compares a five-week-old tensor list against a
fresh snapshot and reports a defect that does not exist, on exactly the boxes that have been used the longest (a
fresh clone passes).  The class also covers a re-quantized or re-split upload, a renamed tensor and a repository
whose default branch moved — anything that changes the header without changing the path.  And the fix is free: the
commit id is already in the response the fetch layer reads to find the filename.
