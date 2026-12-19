# Issue #571: hub-header churn (ggml.h) at recuts

**Status: RESOLVED at r571 (2026-12-19), release `v20-c4b6890f8-r571`.**

The reporter measured a full-tree rebuild on the r565 -> r568 recut (563 objects, 0 ccache hits) caused by a
`ggml.h` delta consisting of one removed declaration plus comment edits, and proposed extending the r508/r509
placement discipline.

**Fix shipped in r571:**
* The delivery-only function declarations moved out of `ggml/include/ggml.h` into narrow feature headers that
  `ggml.h` does not include: `ggml-meta.h`, `ggml-ext.h`, `ggml-hc.h`, `ggml-qsa.h` (all in
  `GGML_PUBLIC_HEADERS`). `ggml.h` keeps only the `GGML_MAX_SRC`/`GGML_FA_EXT_SRC_*` macros, the `GGML_OP_*`
  enum slots and the GDN declaration wording.
* `scripts/check-hub-header-churn.py` (validate-set check 13) reconstructs the hub headers from the previous
  release tag and the working patch set on `release.json.base` and fails any comment/whitespace-only change.
* Delivery-caused compile warnings were removed across the touch sites; a clean no-cache `all` build reads 0
  compiler warnings (13 `ld.lld` loop-unroll device notices remain).

**Measured fan-out (`rebuild-matrix.sh`, `ggml-hip`, gfx1201):** `ggml.h` 259 objects (100 FA instances);
`ggml-meta.h` 1, `ggml-ext.h` 2, `ggml-hc.h` 1, `ggml-qsa.h` 1 object, plus caller TUs.

**Verification:** `validate-set.sh` PASS (strict 21/21, closure 0, syntax 66 <= 76, rung rows explained,
hub-header churn OK), clean no-cache `all` build rc 0 / 0 compiler warnings, `gate-prefill-logits.sh` PASS
0.000017 / 99.922 %, coherence dense 4B `111 chars sha=7e6229b260f6`, `check-offline-tests.sh` PASS,
`check-shlib-symbols.sh` 16/16, `check-gen-docs.sh` OK, GPU journal clean.

**Issue record:** reply `#issuecomment-7870700711` (see `ISSUE-REPLY.md`); issue closed as completed.
**Release record:** `WORKLOG.md` 261219.013 (fix) and 261219.014 (release actions); `INVARIANTS.md` r571;
`patches/README.md` 261219.013; `CONTRIBUTORS.md` (@noctrex).
