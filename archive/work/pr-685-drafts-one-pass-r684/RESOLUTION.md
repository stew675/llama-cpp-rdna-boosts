# PR #685 resolution -- one drafter pass for the draft blocks of several slots (`--no-kv-unified`) (r689, 2026-12-29)

**Outcome:** accepted and integrated into existing block `0012`.  No block added, renumbered or retired; no CLI
option or `#define` added; one new environment variable (`LLAMA_KV_ISWA_EQUAL_BATCH`, default on, `=0` kill
switch) catalogued in `DIAGNOSTIC.md` / `ENVIRONMENT.md` §78.  The PR's submission directory was carried here
whole (no stub).  The change folds into block `0012`: `src/llama-batch.cpp`, `src/llama-batch.h`,
`src/llama-kv-cache-iswa.cpp` and `tests/test-batch-alloc.cpp` (`seqs_equal_predicate`).  A pre-existing finding
outside this PR is reported in the record: `scripts/gate-server-arms.sh` has a missing Flash-Next drafter path on
this box and a stale `35b10` baseline that reads identically on stock r688 and this tree.

## What the PR proposed

One patch (+21/-1, 3 files) adding `llama_batch_allocr::seqs_equal(n_ubatch)` and selecting `split_equal()` instead
of `split_seq()` in `llama_kv_cache_iswa::init_batch()` for an `embd_all` batch on a non-unified iSWA KV cache when
the batch holds several equal-length singleton sequences that fit one ubatch.  The draft blocks of several server
slots (`-np N --no-kv-unified` with DFlash/DFlash2) therefore run as one drafter pass instead of one per slot.  The
contributor measured on a 7900 XTX (ROCm 10.1, Glimmer 1.5 30B UD-Q4_K_XL + DFlash2 Q4_K_M, q8_0 KV, 64K/slot):
-7.0/-7.5 % (2 slots, sampled n7), -5.6 % (2 slots greedy n7), -1.5 % (2 slots n15), -6.6/-5.9 % (4 slots
sampled/greedy), single-slot same text; accepted out of 7200: 5908 vs 5905 (2 slots n7), 6201 vs 6199 (2 slots
n15), 5764 vs 5809 (4 slots).  The PR disclosed that with two or more slots the draft batch is wider and the reply
text may change, and that the plain `llama_kv_cache` has the same split (left alone).

## Independent assessment

**Sound and reproduces on gfx1201 (1x R9700, ROCm 10.2, same model/drafter/workload, the PR's `multi.py`).**
Single slot greedy n-max 7 is byte-identical (`20e7f3e5f5`, accepted 1400/2036, step 53.8 -> 53.6 ms).  2 slots:
step 60.2 -> 53.4 ms sampled n7 seed 1500 (-11.3 %, t/s/slot 67.2 -> 73.0), 68.0 -> 61.7 ms greedy n7 (-9.3 %),
63.5 -> 60.1 ms greedy n-max 3 (-5.4 %, text identical `148300076b`), 67.2 -> 68.1 ms greedy n-max 15 (+1.3..1.5 %
per pass; the PR's gfx1100 read -1.5 %).  4 slots: 107.3 -> 91.2 ms sampled n7 (-15.1 %), 136.2 -> 119.5 ms
greedy n7 (-12.3 %, accepted 5787 -> 5809 of 7200, matching the PR's 5809), 92.3 -> 79.2 ms greedy n-max 3
(-14.2 %).  Repeated runs identical; GPU journals clean.  Full table:
`benchmarks/2026-12-29-pr685-drafts-one-pass.md`.

**Findings / adaptations:** (1) added the default-on kill switch `LLAMA_KV_ISWA_EQUAL_BATCH` (`=0` restores
`split_seq`), which reproduces stock exactly on the 2-slot greedy n7 arm (`e1e936565c`, 5941/7010, 68.0 ms vs
default `cf16f54016`, 5957/7047, 61.6 ms); (2) added `tests/test-batch-alloc.cpp` `seqs_equal_predicate` covering
the predicate's accept and four decline branches plus the `split_equal` whole-sequence result (64 tests / 454
assertions, 0 failures); (3) documented the multi-slot text class as `GREEDY-PURITY.md` §145 (single-slot is the
text oracle; a merge changes draft rounding by design), and the n-max 15 gfx1201 regression in the benchmark
record; (4) left `llama_kv_cache::init_batch()` untouched (same per-sequence split, no measured drafter there) and
kept the PR's scope to the iSWA cache; (5) no numeric-defaults row: this is host-side batching with no prefill-logit
change (canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %), and the PR's change moves only draft-side
logits/acceptance in the multi-slot server shape.

**Pre-existing observation (not this PR):** `scripts/gate-server-arms.sh` cannot run its Flash-Next arms on this
box (hard-coded `.../Flash-Next/Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf` missing; the file lives under `shared/` with a
symlink in `GSQ-RCO-IQ3_S/`), and its `35b10` baseline is stale on the current tree: both stock r688 and this
tree read `0.82857 / a326ff3bdb3b` for both slots, against the recorded `0.59559 0.60000 / 10050d7d1b2f
df3deb00c56b`.  The PR does not move that arm (stock == PR).  Reported to the maintainer; no gate was edited here.

## Integration

PR #685 was merged into `main` (`1d82654684cabf29aa0e8a7fc1a8d42e9854806f`) for the formal merged-PR acknowledgement; the submission directory was carried here whole (no stub).  Change folded into block `0012` (`scripts/fold-into-blocks.py`, owner = last old block touching `llama-batch.cpp`,
`llama-batch.h`, `llama-kv-cache-iswa.cpp` = `0012`, explicit owner for `tests/test-batch-alloc.cpp` = `0012`);
every untouched rung preserved; final tree `50c5574817dd1be6fc22eb97dcdbe73907f8d0ba`, derived tip `236bc7cb9`,
release `v20-96585a55b-r689` (base `96585a55b`, 20 official + `0300` = 21 default blocks, 0 optional).

## Validation

**Tree `50c5574817dd1be6fc22eb97dcdbe73907f8d0ba` (derived tip `236bc7cb9`, release `v20-96585a55b-r689`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 1 new env, hub churn 0, credit 66 handles / 265 rows / 0 debt, numeric register 84 rows); `check-credit.sh` PASS; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); `check-gpu-faults.sh` clean; `gate-optional-build.sh` SKIP (0 optional).  Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**.  Coherence: gfx1201 Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1-GPU layer + 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6` and 9B `116 chars sha=0fcee4c7c9cb`.  MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, canonical penalties, `draft-mtp n3` vs none): `none == draft-mtp` all axes R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`; acceptance 0.75801 / 0.71993 / 0.87874 / 0.99462; rates 112.4->212.7 / 110.2->199.4 / 112.7->236.6 / 113.2->253.9 t/s.  `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0 (TG 97.87 / 305.72 / 433.21 t/s).  Block-0012 gates: `gate-ckpt-reuse.sh` PASS (keep 3, created 5<8, A1-A4 text identical, journal clean); `gate-state-pipe.sh` PASS (pipe/copy0/pipe1/read1/banded/banded0 5/5 cycles byte-identical to sync, journal clean); `gate-seqpar.sh` PASS (OFF base recorded from the pre-change r688 tree; ON==OFF `c2179b4c31a2`, KLD -0.000000 / 99.990 %, `-sm relaxed-tensor` engages, journal clean).  `gate-dflash2-adaptive.sh` PASS (greedy `178f9fae450f` on==off, sampled gain 1.1969x, two-slot smoke clean, journal clean); `gate-spec-purity.sh --no-probe --no-four-axis` PASS (plain==draft-mtp 3-device tensor: q8_0 `94d1f9071ec4`, bf16 `9fde951db8b9`).  Cross-arch whole-set `all` builds rc 0 at tree `50c55748` on gfx1100 (`fingon`) and gfx1151 (`halo`); `test-batch-alloc` 64 tests / 454 assertions, 0 failures on all three boxes; GPU journals clean on soar/fingon/halo.

## Records

`patches/README.md` 261229.006; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §78; `INVARIANTS.md` r689;
`GREEDY-PURITY.md` §145; `CONTRIBUTORS.md` PR #685; `MANIFESTS.md` verification row; `benchmarks/2026-12-29-pr685-drafts-one-pass.md`;
`WORKLOG.md` 261229.006.
