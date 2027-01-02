# PR #725 — llama-server completion-first (SRTF) prefill scheduler (r746, 2027-01-02)

**Submission.** Contributor PR #725 (`@zhq445078388` / `yikuaier <445078388@qq.com>`, branch
`wip/server-prefill-ttft-srtf-r735`), one commit adding `wip/server-prefill-ttft-srtf-r735/` (README + a four-file
patch cut against r735/r745).  Merged into `main` for merged-PR acknowledgement; archived at
`archive/work/pr-725-server-prefill-srtf-r746/`.

**Outcome: accepted as an OPT-IN feature (default OFF) and folded into existing blocks `0016` + `0018` + `0019`.**
`LLAMA_SERVER_PREFILL_SRTF=1` enables the completion-first (SRTF) prompt budget, the completion-step duty
exemption and the actual-fill starvation guard from the pure C++17 `tools/server/server-prefill-plan.h` planner.
`LLAMA_SERVER_PREFILL_SRTF_STARVE` (default 4, 1..64) tunes the starvation guard and
`LLAMA_SERVER_PREFILL_SRTF_SKIP_TAIL` (default 0) opts into skipping the near-tail checkpoint break on a completion
step.  Unset/`0` is the legacy fair-share / short-first / water-fill / duty path.

## Why opt-in (maintainer decision, r746)

The contributor's integrated default-on (`SRTF=1`) arm broke two existing default-policy gates on the delivery's
Linux validation: `gate-prefill-short-first.sh` failed (`SHORT_FIRST=0` no longer reached the pre-r694 fair share
because SRTF still overrode scheduling; base and default both read 1.53 s short TTFT) and
`gate-prefill-fairness.sh --quick` failed (its max-min per-pass share check saw only 3 co-batched steps because SRTF
hands the window to one prompt).  Both gates passed with `LLAMA_SERVER_PREFILL_SRTF=0`, confirming the cause.
The contributor's own mixed-wave (`1x4096 + 3x512`) default arm also regressed short-prompt TTFT by +84..97 %
with `SKIP_TAIL=0` (only the opt-in `SKIP_TAIL=1` made it a win), and `SKIP_TAIL` skips the near-tail checkpoint
whose opt-in default-OFF status is the r720 decision.  Integrating it as opt-in preserves the shipped default
policy and all existing gates unchanged.

## Integration polish

1. **Default OFF** (`LLAMA_SERVER_PREFILL_SRTF` value-gated `1`; requires `LLAMA_SERVER_PREFILL_FAIR` on;
   header no longer claims cross-arm 0-ULP text identity).
2. **Recurrent planner fix.**  On Qwen3.5-4B (hybrid/recurrent), the submitted plan could give a continuing prompt
   a sub-ubatch partial budget that the production fill loop rounds up to one whole ubatch, letting a lower slot
   take the batch room allocated to a higher-priority completing prompt.  A new `config.room` carries the real
   batch room (`n_batch_fill - batch.size()`); the planner allocates whole ubatches in SRTF order and leaves a
   sub-ubatch remainder unallocated once any prompt has taken tokens (the issue #547 `room < n_ubatch` partial
   fallback stays).  Unit test 435 -> 438 checks with new recurrent completion-first cases.
3. Folded by `scripts/fold-into-blocks.py --fix-whitespace` onto r745 (`base` `2836c22f3`, old tip `f2fc15aaa`):
   `0016` (`tools/server/server-prefill-plan.h` explicit owner), `0018` (`tests/CMakeLists.txt` +
   `tests/test-server-prefill-ttft.cpp`), `0019` (`tools/server/server-context.cpp` last-touch).  No block
   added/renumbered/retired, `0300` unchanged, no hub header / CLI option / `#define` / TODO / numeric row.
4. Docs `ENVIRONMENT.md`/`DIAGNOSTIC.md` §91, `CONTRIBUTORS.md` PR #725 `register`, `scripts/README.md` gate 103,
   `scripts/check-offline-tests.sh` required list (sixteen delivery tests).

## Contributor's Windows 11 / dual-R9700 (`gfx1201`) arms (theirs)

10 runs (`c=4`, `n=256`, `--no-cache-prompt -cram 0 --no-context-shift`, `ROCBLAS_USE_HIPBLASLT=0`):
`M4b-1` (`2x IQ3_S -sm tensor`) `SRTF1` med TTFT -17.7 % / max -18.5 % / wall -8.9 % / span -9.3 % / agg decode
sum +2.2 %; `SRTF1_SKIP` min -47.4 % / med -27.6 % / max -21.1 % / wall -4.8 % / decode sum -13.6 %.  `M4b-2`
(`2x Q4_K_M -sm layer`) `SRTF1` max -30.8 % / wall -2.5 % / decode sum -6.8 %; `SRTF1_SKIP` med -42.1 % / max
-44.4 % / wall -14.5 %.  Mixed `1x4096 + 3x512`: default `SRTF1` short-3 median +83.94 % / long max -11.3 %;
`SRTF1_SKIP` short -19.3 % / long -16.9 % / wall -7.2 % / agg decode sum +2.96 %.  Batch-order changes move
per-request text hashes on near-ties; no cross-arm 0-ULP claim.  Full tables in the archived submission README.

## Local validation (Linux / ROCm 10.2, gfx1201)

- `test-server-prefill-ttft`: **438/438** checks pass, all **16/16** `--falsify-ttft-*` controls RC=1 (Linux
  clang++, release `-DNDEBUG`); `validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree
  `2e7677e1e9c8b5e5c82c06470c5ade8651cd4518`, derived tip `b846601c4`, whitespace OK, closure 23 within ratchet 32,
  block syntax 73/76, rung 0 unexplained / 0 moved / 4 new, hub churn 0, credit 69/302/0, numeric 120 rows,
  host-alloc clean).
- New gate **103** `scripts/gate-prefill-srtf.sh` **PASS**: default and `SRTF=0` read `srtf = off` and one solo
  hash; `SRTF=1` reads `srtf = on, starve = 4, skip_tail = off`, keeps single-request text identical, short TTFT
  1.60 -> 0.45 s (3.5x sooner), short solo/overlap/cross-arm hash identical, long prompt under a 1.5K stream
  finishes in 1.6x solo with one hash, `on_skip` census `('on', 2, 'on')`; `--self-test` rejects `SRTF=0` as on.
- Existing scheduler gates on the new default: `gate-prefill-fairness.sh --quick` PASS, `gate-prefill-duty.sh
  --quick` PASS, `gate-prefill-short-first.sh --no-faults` PASS (base 1.56 -> default 0.46 s, 3.38x),
  `gate-prefill-progress.sh` PASS 7/7, `gate-ckpt-short-tail.sh` PASS (2.11x short-prompt tail win).
- Whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16 OK; `check-gen-docs.sh` OK; `check-offline-tests.sh`
  PASS (4 environment-exempt, sixteen delivery tests incl. `test-server-prefill-ttft`); `gate-optional-build.sh`
  SKIP (0 optional); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** vs the recorded gfx1201 base
  (device 1, same model/corpus/settings, `--allow-base-mismatch` because GPU0 carried a persistent proxy);
  coherence 4B `111 chars sha=7e6229b260f6` (1-GPU layer and 3-GPU tensor); `llama-batched-bench -npp 16 -ntg 32
  -npl 1,4,8` rc 0 on 3-GPU tensor 27B Q8_0 (Q8_0 KV, TG 32.03 / 139.74 / 228.09 t/s); GPU journals clean.
- Remote validation: gfx1100 (`fingon`) and gfx1151 (`halo`) whole-set `all` build rc 0, `check-shlib-symbols.sh` 16/16, coherence 9B `0fcee4c7c9cb` / 4B `7e6229b260f6`, gate 103 PASS (4.35x / 4.55x short TTFT), halo canonical `gate-prefill-logits.sh` `0.000654 / 98.833 %` PASS; fingon's unpinned gfx1100 canonical base (2026-12-30) reads `0.001720 / 97.539 %`, a pre-existing reference drift (non-server delivery files byte-identical to r745; `llama-perplexity` links no server code).
