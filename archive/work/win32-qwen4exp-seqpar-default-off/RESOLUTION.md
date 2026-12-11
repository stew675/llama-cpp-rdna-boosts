# RESOLUTION — PR #475 promoted into block `0010` at r482

**Verdict: ACCEPTED IN PRINCIPLE AS SUBMITTED, and promoted in one release.**  The submission's own `README.md` and
patch are kept beside this file verbatim (the record of what was proposed, never rewritten); this is what the
delivery decided and what it shipped.

- **Release**: `v19-8e821c729-r482`, block `0010`, tip `d38700e3b`, tree `13ee51b2b…`.
- **Shipped change**: `LLAMA_SEQPAR` defaults **OFF** on `_WIN32` and stays **ON** everywhere else.  The not-engaged
  line distinguishes the platform default from a user-set value (`LLAMA_SEQPAR=1` forces the split on).  In
  `patches/0010-…`: 2 hunks in `src/models/qwen4exp.cpp`.
- **Credit**: `Co-authored-by: yikuaier <445078388@qq.com>` on the block `0010` commit (`CONTRIBUTORS.md`,
  `register` row updated to `co-author`).
- **Placement**: block `0010` (the qwen4exp family, "the block whose label owns the file"), as the submission asked.
  The guard also lands beside the line it guards even though block `0000` introduced the predicate — a later block
  may edit an earlier block's line, and the file-set reconciliation reports the moved row as `NEW/INFO` only.

## What was verified here, and what was not

Verified on the linux box (2× gfx1201, this session):

| claim | result |
|---|---|
| the patch applies | **zero-offset at the r481 tip**, not only at the r476 base it named |
| "40 layers = 80 `all_gather` collectives per ubatch" | **exact**: `graph: sequence parallelism (LLAMA_SEQPAR) on: T = 2048, 80 token_scatter + 80 all_gather nodes per graph`, `n_layer` 40, `block_count` 41 → 2 per layer |
| "single-GPU and non-`-sm tensor` never enter it" | **true** (`split_mode != TENSOR` returns not-engaged; 1/2/13/64-token ubatches all print `not engaged`) |
| "zero change on Linux / non-Windows" | **proved with the preprocessor**: the TU's token stream is byte-identical with `__LINE__` pinned (245 050 tokens, one sha256), and `clang -D_WIN32 -U__linux__ -fms-extensions -fdeclspec -fsyntax-only` on the patched TU reads 0 errors / 0 diagnostics from the file |
| the Windows arms (+40…50 % pp2048, +49 % 16K server prefill) | **not verifiable here** — no Windows host; recorded as the contributor's, the r466 item-5 / r479 evidence model |

**A counter-measurement decided the shape.**  On this box, keeping the split is worth **+13.5 % pp2048 / +13.2 %
pp8192** (2× gfx1201 `-sm tensor`, Qwen4-35B-A3B Q8_0, `-b/-ub 2048`, 3 reps, both orders; reversal: +15.9 % at
pp2048).  At the default `-ub 512` the same A/B is inside the band (+0.9 % / +1.8 %).  So the per-platform default is
the only correct shape: a global flip would have been a ~13 % prefill regression here.

## Corrections to the submission's claims (recorded, not silently rewritten)

1. **The decode row cannot be an effect of this change.**  The submission's `llama-server` table reports decode
   `79.4 → 86.0 t/s (+8.3 %)`; decode and verify graphs never engage sequence parallelism (the floor is 17 tokens),
   and the submission's own "Change" section says so.  One run, no repeats — it is noise, and it is not recorded as a
   win (`INVARIANTS.md` r482 item 2).
2. **"…keeping the residual stream in pure F32" names the wrong gathers.**  The 80 bf16-wire gathers are the per-layer
   attention-output and FFN-input *activation* gathers (`sp_gather(cur, sp_wire)`, 2 per layer); the residual-stream
   gathers (`sp_gather(res_hc)`) were already the F32 wire.  The direction of the claim (fewer roundings with the
   split off) is right.
3. **Baseline label.**  It targets `r476`; by promotion the tip was `r481`, where the patch still applied zero-offset.
   Retargeted in the delivery's record rather than in the submission.

## The delivery's additions

- `RDNA_ALLOW_NEW_TREE=1` in `apply-all.sh` + the `make-release.sh` derivation: a release that MOVES the tree could not
  use the r478 derivation, because it asserts the applied tree equals the field it is computing (`INVARIANTS.md` r482
  item 4).  Found while cutting this release, fixed in it.
- `tokens %lld` for the QSA derived-visibility census (`%d` against an `int64_t`): a pre-existing `-Wformat` warning
  and a latent truncation, fixed in block `0012` where the line lives (`INVARIANTS.md` r482 item 5).
- Docs: `DIAGNOSTIC.md` §21 + `ENVIRONMENT.md` §21 (the per-platform default and the measured Linux counter-case),
  `patches/README.md` block `0010` note, `CONTRIBUTORS.md`, `INVARIANTS.md` r482, `WORKLOG.md` 261211.007.

## Gates (all PASS, recorded against tree `13ee51b2b`)

`validate-set` (fresh-tarball strict apply → `13ee51b2b`, checksums, credit, Windows portability, file-set
reconciliation 0 unexplained, closure 10/32 ratchet, both optional artifacts re-applied), the whole set's `all` build
at the tip, `check-shlib-symbols` (16/16), `gate-optional-build` (gate 47, cumulative optional tree `72eb7e679…`),
`gate-prefill-logits` (mean KLD **0.000000**, same-top-p **100.000 %** — the compiled-out reading, a redundancy check
and not evidence about the change), `check-gpu-faults`, `build-containers.sh --check-module` (11 arches), and the
coherence arms byte-identical across the two trees (4B 2-device and 3-device `sha=9bf26f362e01`, 35B 2-device tensor
with the split engaged `sha=d2e48555672f`, plus the `-lv 4` census showing the Linux default still engages the split
and `LLAMA_SEQPAR=0` still reads `LLAMA_SEQPAR=0`).
