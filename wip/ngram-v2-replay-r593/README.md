# speculative: ngram-v2 drafter and replay rollback as deep as the n-gram draft, ported from rdna-lab (r593, revised)

The revision of #576 after your review. Thank you for reopening it, and for the zero-draft finding: it was right, and
it is fixed at the source rather than only documented (below).

Two ports from rdna-lab (Chris, @MrLordCat, https://github.com/MrLordCat/llama.cpp-rdna-lab, commit `f7013ff7`;
design and measurements in its `docs/research/experiments/D169_ngram_v2.md`). The ideas and the original code are
his, and the two ported patches carry `Co-authored-by: Chris`. Ours is the fit into the delivery, the verify-only
keep rule below, and the measurements on one RX 9070.

The test-reference fix is now its own PR (#589); this one sits on top of it.

| Switch | What | Default |
|---|---|---|
| `--spec-type ...,ngram-v2` | exact suffix matcher over prompt plus accepted tokens (`--spec-ngram-v2-n-match` 12, drafts up to `--spec-ngram-v2-n-max` 63), with rdna-lab's agreement rule and re-anchoring; chains with the model drafters like `ngram-mod` | not in any default chain |
| `LLAMA_NGRAM_V2_REPLAY=1` | raises the target's `n_rs_seq` to the longest enabled n-gram draft (ngram-v2 63, ngram-mod 64, ngram-map `size_m`), so a partly accepted long n-gram draft takes the existing `COMMON_CONTEXT_SEQ_RM_TYPE_RS` path (a device `seq_rm`) instead of the server's host checkpoint (`use_ckpt_tgt` save, restore, second verify) | off (opt-in, reasons below) |
| `LLAMA_NGRAM_V2_REANCHOR` | ngram-v2 re-anchoring after an edit in a copied input | on (`0` = off) |
| `LLAMA_NGRAM_V2_TRACE` | prints re-anchoring counts at exit | off |

## Rebased onto r593 (2026-12-22)

Thank you for finding and fixing the head-256 WMMA bug in r588; it is what the gfx1100/gfx1151 failures were, and the
reason #589's default is now `all` (see #589).

- **One code change, from r591's NemoChonk fold.** r591 caps NemoChonk's rollback window under a tensor split
  (`n_rs_seq_draft_cap`, a split state holds 16 segments). 0002's raise ran after that cap, so with
  `LLAMA_NGRAM_V2_REPLAY=1` it would have lifted `n_rs_seq` back over it. 0002 now leaves a window that is a hard draft
  cap as it is, with a warning (`n_rs_seq_replay = N ignored: the recurrent rollback window W is a hard draft cap
  here`); the comment and the commit message list the case. Not run here (one card, no NemoChonk); the change is the
  one condition and the message.
- Otherwise the patches are unchanged in substance; no conflict on r589 or r593. One docs change in 0004 since r579:
  `docs/speculative.md` lists every arch that 0002's `arch_replays` holds (Qwen3.5/3.6/3.8, Qwen4, Clover MoE,
  NemoChonk, the KDA family); NemoChonk and Clover MoE were missing.
- `ENVIRONMENT.md` §3, the `LLAMA_NGRAM_V2_REPLAY` row: you offered to take this in the fold; since it was ours to
  begin with, it is fixed here. The retracted "-30 %" is gone, the opt-in reason is the memory, `-np 1` and the
  wide-verify text movement, with the measured gains, and `nemochonk` is in its arch list.
- Strict `git apply` (`--whitespace=error-all`, no `-3`) of #589 and 0001-0004 on `7ff751287`: clean, and with the
  DFlash PR on top the tree equals the tested branch (`2fe3139f6`).
- Your repo checks on the stacked r593 tree: `check-offline-tests` (CPU test build; 2 environment-exempt,
  `test-conversion-fp8` and `test-kv-cache-scales`), `check-gen-docs`, `check-tree-hygiene --diff-from 7ff751287`,
  `check-shlib-symbols` (HIP and CPU builds), `check-credit` and `validate-set`: pass.

### Measured on r593

Linux, ROCm 10.2, one RX 9070 (gfx1201, 16 GB), Ryzen 9 5900X, 64 GB DDR4, PCIe 4.0 x16. Default environment in every
arm (none of the router's switches); the Qwen3.6 arms keep the expert cache off (`MOE_EXPERT_CACHE_MIB=0`), since
unset it fills this 16 GB card.

- `test-recurrent-state-depth`: line for line the r589 result (see #589): Qwen3.8 PASS by default, with `8,32` and at
  depth 63; Qwen3.6 96 failures, the MoE baseline.
- Text, 512 tokens greedy, our four prompts plus `e0`, the same edit prompt again from the edit set (both copies give
  the same no-drafting text), Qwen3.8-27B GSQ-RCO IQ3_S (`-c 8192 -ctk q4_0 -ctv
  q4_0`). Every arm gives exactly its r589 text. Without drafting this PR's build equals plain r593 (5/5; Qwen3.6
  4/4). Where a drafted text leaves the no-draft text, we traced the first differing token: every one of ours is a
  near-tie, a top-2 margin of 0.010 to 0.063 against a median of about 9 to 11.

  | arm | differs from no drafting on | first difference, top-2 margin |
  |---|---|---|
  | ngram-v2, replay off | both edit copies | 0.018 |
  | ngram-v2, replay on | python, mixed, both edit copies | 0.010 to 0.058 |
  | ngram-v2 `n_max 7`, replay on | none | |
  | ngram-mod, replay off | `e0`, exactly as plain r593's ngram-mod | (plain r593's own, below) |
  | ngram-mod, replay on | both edit copies | 0.021 to 0.063 |

  Plain r593's own ngram-mod also leaves no drafting on `e0`, at a confident token (margin 2.97); that is
  the >8-row verify drift your startup warning describes, and this PR does not change it (replay off gives the same
  text).
- Speed, Qwen3.8, 3 rounds, decode t/s averaged over the five prompts (r589 in brackets):

  | arm | replay off | replay on | gain |
  |---|---|---|---|
  | no drafting | 39.46 (39.44) | | |
  | ngram-v2 | 52.74 (52.75) | 53.71 (53.78) | +1.8 % (+2.0 %) |
  | ngram-mod | 46.96 (47.02) | 48.80 (48.84) | +3.9 % (+3.9 %) |

  On the edit prompt alone: ngram-v2 93.70 to 97.81, ngram-mod 69.45 to 77.10.
- Measured on r589 with the same patches (not rerun on r593): Qwen3.6-35B-A3B ngram-v2 105.8 to 114.2 t/s with replay
  (about +8 %, +4.7 to +11.4 % by prompt); Qwen4-35B-A3B with MTP n-max 3: 92.5 alone, 101.7 with your ngram-mod,
  95.1 with ngram-v2 and 97.2 with ngram-v2 and replay (+2.2 %). On Qwen4 your ngram-mod beats ngram-v2.

### Earlier, on r579 (2026-12-21)

The r579 rebase moved one context line in `src/llama-context.cpp` (r579's NEMOCHONK note sits where 0002 introduces
`arch_replays`; both kept). Text then: plain equalled plain r579 on our four prompts, and so did ngram-mod with
replay off; with replay on, ngram-mod differed on 1 of 4 (edit) and ngram-v2 on 3 of 4, and ngram-v2 with replay off
differed on 1 of 4 (edit), which is new since r578 and not traced yet. That last one is the difference you reproduced
on r586, and it makes the r578 line below ("ngram-v2 without replay is identical to no drafting on all four prompts")
wrong on the current release.

Everything below this point was measured on r578.

## How it fits the current rollback architecture

As you described it: on r578 the replay engine is already the rollback engine for the replay archs, and the model
drafters raise `n_rs_seq` through `need_n_rs_seq()` up to the 15-token clamp. The n-gram drafters are model-free, so
`need_n_rs_seq()` returns 0 for them (or only the model drafter's depth when chained), and a draft longer than
`n_rs_seq` falls back to the host checkpoint. `n_rs_seq_replay` raises the target's depth to the n-gram draft
length, so those partial accepts take the device `seq_rm` path. It replaces nothing.

## What arming the depth changes, measured on r578

Your finding: with zero drafts, `LLAMA_NGRAM_V2_REPLAY=1` changed the greedy text, because the keep rule was size
alone (2..`n_rs_seq` + 1 tokens) and at depth 63 a short prefill chunk was kept pending, which moved it from the
chunked GDN kernel to the sequential one.

The fix (patch 0003): one keep rule, `llama_rs_replay_keep()`, shared by `find_slot` and the graph. Up to depth 15 (the
model drafters) it is unchanged, so MTP and DFlash keep their exact graphs. In the deep form a ubatch is kept only
when every token wants its logits, i.e. a verify. A prefill chunk is not kept (`rs_max` 0, so a rollback into it is
refused like any batch wider than the depth) and takes the plain kernels. Graph reuse already compares
`n_outputs`, so a kept and a plain ubatch of one size never share a graph. `test-recurrent-state-depth` gets a Phase E
(listed depths above 15): a prefill-shaped batch (last logits only) must not be kept.

Before and after, on the zero-draft shape. Qwen3.8-27B GSQ-RCO IQ3_S, your `prompts/reasoning.txt` through the chat
template with reasoning on, 128 tokens greedy, `-b 120 -ub 120` (the 385-token prompt ends in a 25-token chunk), 
`--spec-type ngram-v2 --spec-ngram-v2-n-match 256` (no draft can match). The per-token log-probabilities of the
chosen tokens, hashed:

| build | plain | plain, second run | `LLAMA_NGRAM_V2_REPLAY=1`, zero drafts |
|---|---|---|---|
| before (keep by size) | `1530baad79fb` | `1530baad79fb` | **`4f2fba327549`** (99 of 128 positions differ, up to 0.047; text the same here, so only the logprobs show it) |
| after (patch 0003) | `1530baad79fb` | `1530baad79fb` | `1530baad79fb` |

Plain is bit-reproducible run to run on this one-GPU shape, so the difference before is the switch, and after the fix
the switch moves nothing until a draft is verified. (The "before" build is our r573 stack with the same patches 0001
and 0002; r573 to r578 changed none of `gated_delta_net.cu`, `delta-net-base.cpp`, `llama-memory-recurrent.*` or
`llama-graph.cpp`, and plain gives the same hash on both builds.)

The text matrix (with and without drafts, `n_max` 7 and the default 63, ngram-v2 and ngram-mod), hashes against the
plain arm of the same build:

Same model and prompt, default `-b`/`-ub` (the prompt is one ubatch), 128 and 256 tokens (`run52.sh`, `text52.jsonl`).
"plain" is `--spec-type none`; every arm of the after-fix build:

| arm | drafts (n=256) | n=128 | n=256 |
|---|---|---|---|
| ngram-v2, `n_match 256` (no draft can match), replay off | 0 | = plain | = plain |
| the same, replay on | 0 | = plain | = plain |
| ngram-v2 (n_max 63), replay off | 188 | = plain | = plain |
| ngram-v2 (n_max 63), replay on | 188 | = plain | = plain |
| ngram-v2 `--spec-ngram-v2-n-max 7`, replay on | 84 | = plain | = plain |
| ngram-mod, replay off | 192 | = plain | = plain |
| ngram-mod, replay on | 192 | = plain | **differs** (`737a7a328b19`) |

The before-fix build gives the same table, including the one difference: that is a verify wider than 16 rows taking
the sequential kernel (below), not the prefill path. Your 42-token-chunk case does not arise with this prompt and
batch size, which is why the zero-draft shape above was forced with `-ub 120`.

So what remains, and what the README claimed too narrowly before:

- Prefill and draftless decoding: unchanged by arming the depth (above).
- A verify batch of 2..`n_rs_seq` + 1 rows is kept and runs on the sequential GDN kernel. Up to 16 rows that is what
  the same width does with the switch off (the chunked path takes only batches above `GDN_CHUNKED_MIN_TOKENS` = 16).
  Above 16 rows the switch-off arm chunks the first `W - 16` rows and runs a 16-row sequential tail, so the arithmetic
  differs and a greedy near-tie can flip. That is the wide-verify trade the delivery already documents for verifies
  above 8 rows (`GREEDY-PURITY.md`), and it only happens with drafts longer than 15. With `--spec-ngram-v2-n-max 7`
  the text is plain's.
- Memory: the recurrent buffer of one sequence on the 27B is 163 MiB at depth 3 and 367 MiB at depth 63.
- Saved states above depth 15 carry live-range rows. As you found, `state_read_data` refuses that form in a context
  whose tensor is on the meta buffer, so a state saved at that depth by a single-GPU or `-sm layer` context does not
  load into a `-sm tensor` one. Documented in the catalogue row; making the meta reader accept it is possible but is
  not in this PR.

## Default: opt-in, and why

It stays `=1` to turn on. The default-on policy asks for a documented reason, and there are two:

- Qwen4-35B-A3B GSQ-RCO Q3_K with host experts (`-ncmoe 14`), MTP `n_max 3` in every arm, 3 interleaved rounds,
  idle machine (`run56.sh`, `speed56.jsonl`): MTP alone 109.9 t/s [105.5-110.4], + ngram-mod 116.2 [115.8-116.2],
  + ngram-v2 110.6 [109.9-110.8], + ngram-v2 with replay **113.7** [113.6-114.1]. The r555 "-30 %" is not reproduced
  on r578 with the verify-only keep: replay is +2.8 % over ngram-v2 without it, and ngram-mod is still the best n-gram
  partner on this model. Text: the replay arm is identical to MTP alone on all four prompts; ngram-v2 without replay
  differs from MTP alone on the edit prompt (cause not isolated). The old "-30 %" was measured at `-ncmoe 12` on
  r555; this is `-ncmoe 14` on r578, so the two are not the same setup.
- A verify above 16 rows changes arithmetic (above), so a setup that values purity beyond 8 rows keeps it off.

- The gain is small. Qwen3.8-27B IQ3_S, no other drafter, `-c 8192 -ctk q4_0 -ctv q4_0`, our four prompts, 512
  tokens, 3 interleaved rounds (`m1-576-speed.sh`, `m1-576-speed.jsonl`), t/s median [range]:

  | arm | mean | code | mixed | edit | reasoning | drafted / accepted |
  |---|---|---|---|---|---|---|
  | none | 38.7 [38.7-38.7] | 38.7 | 38.7 | 38.6 | 38.7 | |
  | ngram-v2 | 51.7 [51.6-51.8] | 38.0 | 38.8 | 91.4 | 38.7 | 2298 / 1032 |
  | ngram-v2, replay | 52.3 [52.3-52.3] | 38.2 | 38.8 | 93.6 | 38.6 | 2250 / 1002 |
  | ngram-mod | 47.6 [47.6-47.6] | 38.7 | 38.7 | 74.4 | 38.7 | 1101 / 819 |
  | ngram-mod, replay | 47.9 [47.9-47.9] | 38.6 | 38.6 | 75.8 | 38.6 | 1116 / 813 |

  Replay is +1.2 % (ngram-v2) and +0.6 % (ngram-mod) here, all of it on the edit prompt, the only one these drafters
  draft much on. Text, on r578: ngram-v2 without replay was identical to no drafting on all four prompts (no longer true
  from r579 on, see above); with replay it differs on the mixed and edit prompts, which is the >16-row verify above; ngram-mod differs on edit with and
  without replay.

- Qwen3.6-35B-A3B UD-Q4_K_M with host experts (`-c 16384 -ctk q8_0 -ctv q8_0 -ncmoe 22 -t 12`), ngram-v2 alone,
  seven copy-heavy edit prompts (each asks for a mechanical edit of a real llama.cpp Python file), 1024 tokens,
  3 interleaved rounds (`m1-replay36-r3.sh`), t/s median [range], accepted drafts:

  | prompt | ngram-v2 | ngram-v2, replay |
  |---|---|---|
  | edit-script | 76.8 [75.2-77.7], 461 | 76.3 [76.0-76.6], 466 |
  | type hints | 169.1 [163.8-169.3], 753 | 178.1 [177.4-178.2], 753 |
  | f-strings | 145.4 [143.7-146.9], 864 | 157.9 [157.3-159.3], 864 |
  | rename | 68.9 [68.8-69.1], 849 | 79.2 [79.1-80.7], 850 |
  | docstrings | 116.1 [113.2-116.9], 934 | 132.0 [131.7-134.1], 935 |
  | logging | 69.7 [68.6-69.7], 715 | 83.8 [83.8-85.0], 716 |
  | translate comments | 59.6 [59.5-60.4], 693 | 67.1 [66.4-67.7], 693 |
  | mean of medians | 100.8 | 110.6 (+9.7 %) |

  No drafting runs at 51-52 t/s on these prompts. Acceptance is the same, so the gain is in the cost per step, i.e. the
  rollback path; why the host checkpoint costs more on this setup I have not measured. Each arm's text is the same in
  all three rounds; between the arms it differs on edit-script, docstrings and translate (the MoE batch effect below).
  In an earlier single-prompt run at 512 tokens replay lost 11 % on edit-script, because there the text took another
  path and fewer drafts matched (222 against 317 accepted); per target step replay was cheaper there too (28 against
  35 ms).

So: +1 to +3 % on Qwen3.8 and Qwen4 and about +10 % on Qwen3.6 where n-gram drafts are accepted, against 204 MiB more state on the 27B and text movement on verify
batches wider than 16 rows. That is why it stays opt-in; the decision is yours to record, and the catalogue row
states both sides.

## Docs, credit, license

In this PR:

- `ENVIRONMENT.md` §3 rows for `LLAMA_NGRAM_V2_REPLAY` (opt-in tuning) and `DIAGNOSTIC.md` §3 rows for
  `LLAMA_NGRAM_V2_REANCHOR` (kill-switch) and `LLAMA_NGRAM_V2_TRACE` (diagnostic). The `LLAMA_TEST_RS_*` rows are in
  the test PR.
- `docs/speculative.md`: an `ngram-v2` section and the two options; `tools/cli/README.md`, `tools/completion/README.md`
  and `tools/server/README.md` regenerated with `llama-gen-docs`.
- `CONTRIBUTORS.md`: not edited here, because its rows go in with the change that lands the work (and
  `check-credit.sh` refuses a row whose block does not exist yet). The two rows, ready for the fold (block numbers
  to be filled in by you), one for Chris (@MrLordCat) for the design and code, one for the port:

| [@MrLordCat](https://github.com/MrLordCat) (Chris, rdna-lab) | **the ngram-v2 drafter and the replay rollback as deep as the n-gram draft** (rdna-lab D169, MIT, commit `f7013ff7`): the exact suffix matcher with the equal-length agreement stop and re-anchoring, the `n_rs_seq_replay` request, the replay-arch raise, and the live-range state format; the design and its measurements are rdna-lab's `D169_ngram_v2.md` | wip `ngram-v2-replay-r593` (not folded) | PR #576 (ported by @katalystnord) | `Co-authored-by` on the ported patches; `third_party/rdna-lab/` |
| [@katalystnord](https://github.com/katalystnord) (David) | **the port of rdna-lab D169 into the delivery and the verify-only keep rule** (PR #576): the fit into the delivery, `llama_rs_replay_keep()` so the deep replay keeps only a verify (prefill and draftless decoding unchanged, after the maintainer's zero-draft finding), Phase E of `test-recurrent-state-depth`, the docs and measurements on one RX 9070 | wip `ngram-v2-replay-r593` (not folded) | PR #576 | **register** |

- `third_party/rdna-lab/`: rdna-lab's `LICENSE` verbatim at `f7013ff7` (MIT, "Copyright (c) 2023-2026 The ggml
  authors", sha256 `94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d`) with a README naming the
  ported files and line ranges, as `third_party/radiance/` does; and a paragraph in the root `NOTICE`. rdna-lab's
  license is upstream llama.cpp's MIT, the same terms as the delivery, so nothing is relicensed; this only records
  where the code came from.
- `wip/CAMPAIGNS.md`: the row for this campaign.

## Packaging

- **Base**: `v20-6a72ead81-r593` (fork tip `7ff751287`), on top of #589's patch; first posted on r573, then r578, r579
  and r589 (the r589 rebase was not posted)
- **Target fold blocks**: `0013` (drafter), `0005`/`0012` (replay and recurrent state)
- **Patches**: 0001 ngram-v2, 0002 deep replay (both `Co-authored-by: Chris`), 0003 the verify-only keep rule
  with Phase E and the verify-shaped narrow reference, 0004 docs
- `git apply` (strict, no `-3`) on `7ff751287` after #589's patch: clean, and the tree equals the tested branch.
- Evidence in this folder: `commands/` (run scripts, clients, `lib.sh` and `models.env` for the shared helpers and
  model paths, and `probe-print-only.diff`, the print-only change to the test used for the batch probe), `results/`
  (one jsonl or text file per run, named as cited above), `logs/` (server and test logs per arm), `prompts/edits/`
  (the seven edit prompts; six are built from llama.cpp's own Python scripts).

## Also run here (r578 with #589, this PR and the DFlash PR applied, one RX 9070)

- Your repo checks: `check-offline-tests` (CPU test build), `check-gen-docs`, `check-tree-hygiene --diff-from
  fe15904dd`, `check-shlib-symbols`, `check-credit` and `validate-set` all pass. Strict `git am` of #589 and 0001-0004
  on `fe15904dd` gives exactly the tested tree.
- Server slot save and restore, Qwen3.8, ngram-v2, replay on and off, two prompts: after `/slots/0?action=restore` the
  text and draft counts equal the run before the save, with the cache reused. The saved state is 694.5 MB with replay
  and 491.7 MB without.
- Two slots (`-np 2 --no-kv-unified`, concurrent requests): replay is refused with its warning ("needs a single slot"),
  and replay on and off give byte-identical texts and draft counts on all 16 requests. Same-prompt pairs give the same
  text in both slots.
- `llama-batched-bench` (Qwen3.8, `-npp 512 -ntg 128 -npl 1,4,8`): within 0.3 % of plain r578, replay on or off.
- qwen35moe (Qwen3.6-35B-A3B Q4_K_M, `-ncmoe 22`): `test-recurrent-state-depth` gives 97 failures by default and 96
  with `EXACT_BAND=all`, line for line the same on plain r578 with #589, so the depth arms add none. That is your
  recorded MoE baseline. In our probe the cause is not the rollback: with host experts, changing only the last token
  of a batch moves the logits of its earlier rows (from 8 or 9 rows up, deterministic, the same with `-t 1`); Qwen3.8
  on the GPU stays exactly 0. We have not traced it further yet.

## Not run here

One gfx1201 card: the multi-device `-sm tensor` / `-sm layer` arms, gfx1100/gfx1151, the KDA arms, and the
prefill-logit gate are yours to run if you take it toward promotion. With the verify-only keep rule the prefill
path is no longer touched by the switch, which should make the prefill-logit gate a no-op check.

_Written with Claude Opus 5.5_
