# PR #576 revision (wip/ngram-v2-replay-r579, stacked on PR #589): not accepted for release promotion as submitted

Reviewed 2026-12-21 against the current release `v20-6a72ead81-r586` (base `6a72ead81`, delivery tree
`31de09c32e4d041e8395a8c5c64d2e4c9a50531d`), PR head `ba9b8d13e95f5ec0c4bf3f3fd2b13d13c61c8b15`.
Reply posted at
[`#issuecomment-7928424238`](https://github.com/stew675/llama-cpp-rdna-boosts/pull/576#issuecomment-7928424238);
the test-PR finding was also posted at
[`#issuecomment-7928425789`](https://github.com/stew675/llama-cpp-rdna-boosts/pull/589#issuecomment-7928425789).
The PR remains open (not closed; the maintainer reopened it after the earlier close).

## Reproduced on gfx1201 / ROCm 10.2

* `#589` and `0001`-`0004` apply cleanly on r586 under `git am --whitespace=error`; the whole-set `all`
  build is rc 0.
* The verify-only keep fix holds: Qwen3.8-27B GSQ-RCO IQ3_S, `-b 120 -ub 120`,
  `--spec-type ngram-v2 --spec-ngram-v2-n-match 256` (zero drafts), `LLAMA_NGRAM_V2_REPLAY=1` reads
  380 chars `sha=0f3b2dea126b`, identical to plain.
* `test-recurrent-state-depth -m <27B IQ3_S> -ngl 99 -c 512`: default PASS (0 failures);
  `LLAMA_TEST_RS_EXACT_BAND=all` PASS (0 failures).
* Server text on the PR's `e0-edit-script.txt` prompt (greedy 512, `-c 8192 -ctk q4_0 -ctv q4_0`):
  plain 1222 chars `sha=33d1d0b2535b`; ngram-v2 replay off 1258 `sha=3fd33ae70177` (591 drafts /
  343 accepted); ngram-v2 replay on 1222 `sha=33d1d0b2535b`; ngram-v2 `n_max 7` replay on same as
  plain; ngram-mod replay on 1265 `sha=8053e8e34c5a`.

## Why rejected for promotion

1. **The test fix fails on gfx1100 and gfx1151 even with `EXACT_BAND=all`.** On their r584 carrier trees
   plus `#589` + `0001`-`0004` (builds rc 0):
   * gfx1100 (`fingon`, RX 7900 XTX), Qwen3.8-27B GSQ-RCO IQ3_S: default `8,32` FAIL 40; `all` FAIL 40
     (same cases, n_rs_seq 8..15, max diff 0.244505).
   * gfx1151 (`halo`, Radeon 8060S), Qwen3.8-27B UD-Q4_K_XL: default FAIL (also n_rs_seq 1..7);
     `all` FAIL 40 (n_rs_seq 8..15, max diff 0.223519).
   * The residual 40 on both arches are rollbacks whose parity matches `n_rs_seq` (8: 2,4,6;
     9: 1,3,5,7; ... up to 15). This lands on the "still fails" side of the `#589` README's own
     `EXACT_BAND=all` diagnostic (reference problem passes, rollback problem still fails), so the
     rollback/test needs isolating and fixing before either PR can be promoted. The `{8,32}` default is
     gfx1201/model-specific and fails n_rs_seq 1..7 on gfx1151.
2. **Claims are stale on the current base.** The README still records r578 measurements and says speed
   was not re-measured on r579, and the r579 note admits ngram-v2 replay-off now differs from plain on
   the edit prompt without tracing it. It still differs on r586 (above). The line "ngram-v2 without
   replay is identical to no drafting on all four prompts" is false on r586; re-measure and trace.
3. **`ENVIRONMENT.md` §3 contradiction.** The row keeps the retracted old justification ("-ncmoe 12 ...
   about -30 %") while the README says that r555 number is not reproduced on r578 with the verify-only
   keep (replay is +2.8 % over ngram-v2 without it at -ncmoe 14; +1-3 % Qwen3.8/Qwen4, ~+10 % Qwen3.6).
   The replay-arch list also omits NEMOCHONK, which `0002` keeps in `arch_replays`. The default
   decision is the maintainer's, but the catalogue row cannot cite the retracted number.
4. **Still WIP-only packaging.** No block fold into `0013`/`0005`/`0012`/`0000`, no `CONTRIBUTORS.md`
   rows (only prepared text), no `patches/README.md`, `INVARIANTS.md`, `WORKLOG.md` or `release.json`
   changes. The promotion arms not run in the submission remain owed: gfx1100/gfx1151 (failing),
   multi-device `-sm tensor`/`-sm layer` state/replay, KDA, prefill-logit, MTP four-axis where chained,
   plus `validate-set.sh`, `check-gen-docs.sh`, `check-credit.sh`, `check-shlib-symbols.sh` on the
   folded tree.

## Correction path

Fix the gfx1100/gfx1151 residual 40 (and make the default gate green on both arches), rebase and
re-measure text/speed on the current release, correct the `ENVIRONMENT.md` row and arch lists, fold
into the target blocks with `CONTRIBUTORS.md`/MIT attribution/catalogue/generated docs and the
maintainer's recorded default decision, and run the full gate set on gfx1201/gfx1100/gfx1151.

## Follow-up 261221.022: gfx1100/gfx1151 failure is a pre-existing FA head-256 WMMA bug, not the PR

Re-investigated on `fingon` (gfx1100) with the PR's no-rollback probe (`LLAMA_TEST_RS_PROBE=1`, fresh
context, decode `n` tokens all-logits, change only the last token).  Qwen3.8-27B GSQ-RCO IQ3_S (head
256, GQA 6, f16 KV) shows a shared row differing at `n=10,12,14,16,20,22,24` (first differing row
always `n-2`, max diff ~0.20, repeat 0), while `-fa off` and `GGML_CUDA_FA_WMMA_256=0` give 0 at every
width.  The delivery's `BEST_FATTN_KERNEL_MMA_F16` WMMA head-256 path (`AMD_WMMA_256B_AVAILABLE`) is
non-causal on RDNA3/RDNA3.5 (gfx1100/gfx1151); the tile path is clean.  `test-recurrent-state-depth`
with `EXACT_BAND=all` fails because its same-width reference changes tail tokens and relies on earlier
rows being independent of later tokens, so the test correctly exposes this delivery bug; `#576`/`#589`
rollback is not at fault.

Repro (both remote trees, r584 carrier + `#589` + `0001`-`0004`):
`LLAMA_TEST_RS_PROBE=1 test-recurrent-state-depth -m <27B head-256 GQA-6> -ngl 99 -c 512`, with
`-fa off` and `GGML_CUDA_FA_WMMA_256=0` as controls.  Posted follow-ups on PR #576
(`#issuecomment-7928929937`) and PR #589 (`#issuecomment-7928929972`); the earlier rejection's WIP-
packaging point is retracted (WIP submission is the intended credit flow) and the `ENVIRONMENT.md` stale
`-30 %` row / arch-list fix is ours to make in the fold.  The RDNA3/RDNA3.5 FA fix (kernel fix or
temporary head-256 WMMA stand-down, measured) is owed at our end.
