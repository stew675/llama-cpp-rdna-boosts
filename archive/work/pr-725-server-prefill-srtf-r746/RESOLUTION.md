# PR #725 resolution -- completion-first (SRTF) llama-server prefill scheduler, opt-in (r746, 2027-01-02)

**Submission.** Contributor PR #725 (`@zhq445078388` / `yikuaier <445078388@qq.com>`, branch
`wip/server-prefill-ttft-srtf-r735`), one commit adding the WIP campaign directory (`README.md` and
`0001-server-prefill-ttft-srtf-r735.patch`, 4 files / 3,626 lines, cut against r735 and rebased to r745).  Merged
into `main` for merged-PR acknowledgement; the whole directory moved here (no `wip/` stub).

**Outcome: accepted and integrated into existing blocks (`0016` + `0018` + `0019`) as an OPT-IN feature (default
OFF), with the polish below.**  The maintainer's r746 decision: default-on `LLAMA_SERVER_PREFILL_SRTF=1` replaced
the documented max-min fair-share / short-first scheduling and broke `gate-prefill-short-first.sh` and
`gate-prefill-fairness.sh --quick` (both passed with `SRTF=0`), while the contributor's own mixed-wave default arm
regressed short TTFT +84..97 % unless the opt-in `SKIP_TAIL=1` was set (which conflicts with the r720 checkpoint
default-OFF decision).  Shipping it opt-in preserves all existing defaults and gates.

## What shipped

- `tools/server/server-prefill-plan.h` *(new, block `0016` explicit owner)*: pure C++17 planner with
  `plan_prompt_budget()` (completion-first SRTF, bounded starvation guard with oldest-waiter-first ordering,
  deterministic FIFO tie-break, recurrent whole-ubatch rules and the issue #547 sub-ubatch-room fallback,
  `req_can_complete()` / `any_completion_ready()`), `prefill_step_prompt_budget()`,
  `prompt_step_budget()`/`cap_prompt_budget_by_room()`, `prompt_fill_this_step()`, `batchable()`,
  `prompt_completes_in_step()`, `next_wait_steps()`, `decide_prefill_now()`, `should_break_checkpoint_tail()`,
  `checkpoint_tail_blocks_completion()` and `user_message_ckpt_blocks_completion()`.
- `tools/server/server-context.cpp` *(block `0019` last-touch)*: `collect_prefill_reqs()` mirrors production fill
  eligibility/anchoring/media/break/completion conditions; SRTF branch in `share_prompt_budget()`;
  `LLAMA_SERVER_PREFILL_SRTF` (opt-in default OFF, requires `LLAMA_SERVER_PREFILL_FAIR`),
  `LLAMA_SERVER_PREFILL_SRTF_STARVE` (default 4, 1..64) and `LLAMA_SERVER_PREFILL_SRTF_SKIP_TAIL` (default 0);
  completion-step duty exemption; actual-fill wait counters; `prefill admission:` census adds
  `srtf / starve / skip_tail`; checkpoint-tail seam helpers.
- `tests/test-server-prefill-ttft.cpp` + `tests/CMakeLists.txt` *(block `0018`)*: Release-active 438-check
  deterministic planner/replay suite and 16 `--falsify-ttft-*` negative controls, added to the required offline
  ctest list (sixteen delivery tests).
- Docs/tooling: `ENVIRONMENT.md`/`DIAGNOSTIC.md` §91, `CONTRIBUTORS.md` PR #725 `register`,
  `scripts/README.md` gate 103, `scripts/gate-prefill-srtf.sh` + `.py`.

## Polish on integration

1. Default OFF (maintainer decision); `LLAMA_SERVER_PREFILL_SRTF=1` opts in; `FAIR=0` disables it; header wording
   states the scheduling-only/no cross-arm text-identity caveat.
2. Recurrent planner fix: `config.room` carries the real batch room so a sub-ubatch partial continuing-prompt
   budget cannot be rounded up by production and steal a completing prompt's room; whole ubatches are allocated
   in SRTF order, leaving a sub-ubatch remainder unused once any prompt has taken tokens (issue #547 fallback kept).
   Added 3 checks (435 -> 438) including recurrent completion-first cases.
3. Folded by `scripts/fold-into-blocks.py --fix-whitespace` onto r745 (`base` `2836c22f3`, old tip `f2fc15aaa`):
   `0016` (`server-prefill-plan.h` explicit), `0018` (`tests/CMakeLists.txt` + test explicit), `0019`
   (`server-context.cpp` last-touch; header at `0016` avoids a closure edge from `0018`'s test).  No block
   added/renumbered/retired, `0300` unchanged, no hub header / CLI option / `#define` / TODO / numeric row.

## Placement and local validation

Release `v20-2836c22f3-r746`, base `2836c22f3`, derived tree `2e7677e1e9c8b5e5c82c06470c5ade8651cd4518`, derived
tip `b846601c4`.

`validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 23 within ratchet 32,
block syntax 73 within 76, rung 0 unexplained / 0 moved / 4 new, hub churn 0, credit 69/302/0, numeric 120 rows,
host-alloc clean); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK;
`check-offline-tests.sh` PASS (4 environment-exempt, sixteen delivery tests); `test-server-prefill-ttft` 438/438 +
16/16 falsify RC=1; gate 103 `gate-prefill-srtf.sh` PASS (default/off `srtf=off`, opt-in short TTFT 1.60 -> 0.45 s
= 3.54x, starvation 1.60x solo, text identity, census, `--self-test`); `gate-prefill-fairness.sh --quick` PASS;
`gate-prefill-duty.sh --quick` PASS; `gate-prefill-short-first.sh --no-faults` PASS (3.38x); `gate-prefill-progress.sh`
PASS; `gate-ckpt-short-tail.sh` PASS (2.11x); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**;
coherence 4B `111 chars sha=7e6229b260f6` (1-GPU layer and 3-GPU tensor); `llama-batched-bench -npp 16 -ntg 32
-npl 1,4,8` rc 0 (3-GPU tensor 27B Q8_0 Q8_0 KV, TG 32.03 / 139.74 / 228.09 t/s); GPU journals clean.  Contributor's
Windows 11 / dual-R9700 arms remain theirs (recorded in `benchmarks/2027-01-02-pr725-server-prefill-srtf.md`).  Cross-arch: gfx1100 (`fingon`) and gfx1151 (`halo`) whole-set `all` builds rc 0, `check-shlib-symbols.sh` 16/16, coherence (`0fcee4c7c9cb` 9B / `7e6229b260f6` 4B), gate 103 PASS (4.35x / 4.55x short TTFT), halo canonical `gate-prefill-logits.sh` `0.000654 / 98.833 %` PASS.  The fingon unpinned gfx1100 canonical base (recorded 2026-12-30) reads `0.001720 / 97.539 %`; the non-server delivery files are byte-identical to r745 and `llama-perplexity` links no server code, so this is a pre-existing stale/unpinned reference, not an r746 change.
