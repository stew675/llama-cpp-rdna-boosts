# PR #512 — resolved: PROMOTED into block `0016` at r544

Submission: `beta/server-text-reuse/` in PR #512 by `@ioctlLR` (`Andrew Ward
<1795310+ioctlLR@users.noreply.github.com>`), cut on r513 (`v19-8e821c729-r513`), tracking issue #506.

## What was submitted

`server-text-reuse.patch` (1 file, `tools/server/server-context.cpp`, +110; sha256
`adc8dd62a1ff3b23b65ec5bee039674bc563f6f4053fa9804df4ddf9d05e6227`): `align_task_tokens()`, called before
`slot_sched.select()`, finds the idle slot with the longest token prefix, walks its cached tokens over the request
suffix's bytes and splices the cached tokens up to the last shared token boundary; special tokens must match by id
and byte offset; media in the suffix skips the splice; default on with `LLAMA_SERVER_TEXT_REUSE=0` as the A/B.
The submission's self-check (`textreuse_test.py`) and README are kept here as submitted.

## Assessment

The feature is sound and the claim reproduces on gfx1201 / ROCm 10.2 (Qwen3.5-4B hybrid): split re-send evaluated
183 tokens (only the new tail) against 3236 with `LLAMA_SERVER_TEXT_REUSE=0`, with the `text reuse:` splice line
present only on the default arm; the special-token guard held (3235 evaluated, no splice past a cached plain-text
`<tool_call>` against a re-sent special token).  The submitted patch also kept the re-cut's mmproj fix (text-only
reuse on an mmproj server: 183 vs 3236 off, real image request 200).

Three defects and two selection leaks were found in the submitted code and corrected in the fold:

1. **`cache_prompt:false` / stateless tasks were re-tokenized from idle slot state.**  The call ran for every task
   type in the combined completion switch and did not check `task.params.cache_prompt`.  Reproduced on the
   submitted build: after seeding a non-canonical split, a `cache_prompt:false` re-send evaluated 2904 tokens
   instead of canonical 2902 and its first-token logprob moved `-0.369307` -> `-0.362929`.  Fixed by gating on
   non-stateless `SERVER_TASK_TYPE_COMPLETION` / `INFILL` with `cache_prompt` true.
2. **A client-supplied invalid token id crashed the server.**  `llama_vocab_get_attr()`/`token_to_piece()` were
   called on the request tail before `launch_slot_with_task()`'s `validate()`.  A completion prompt `[999999999,
   100]` after a seeded slot aborted in `std::out_of_range` (`align_task_tokens` frame; server died) where the
   kill switch returned HTTP 400 `Prompt contains invalid tokens` and stayed alive.  Fixed by validating the task
   tokens before the walk, returning without mutation so the normal 400 path runs.
3. **`n_cmpl > 1` children and `message_spans` were stale.**  Children were cloned before the splice and kept the
   old tokens/spans; a splice that changes the token count left `message_spans` positions pointing into the old
   token list.  Fixed by storing the chat message delimiters in `server_task_params` (`server_task.h`),
   recomputing spans after the splice, and cloning the spliced tokens and spans into `child_tasks`.
4. **Selection leaks.**  The walk could splice from a lora-incompatible slot that `select()` would clear, or
   against a slot when the unpinned similarity path/threshold would not select it.  Fixed with the lora filter,
   the pinned/`slot_prompt_similarity` gate, and a post-walk threshold check.

## Validation here

Primary gfx1201, ROCm 10.2, tree `7aa151c31237d1d3a65e489fcd8a9b259d15da31` (tip `cb2f1bc26`), `Qwen3.5-4B-Q8_0`
hybrid + `mmproj-F16`:

* `scripts/gate-server-text-reuse.sh` (gate 71) **PASS 20/20** on 1 GPU and on 3-GPU `-sm tensor`, GPU fault
  journal clean: mechanism vs kill switch; special-token guard; `cache_prompt:false` canonical token count/greedy
  text/logprob; invalid token HTTP 400 and server alive; ordinary canonical neutrality; `n_cmpl:2`; 2-slot
  `--no-kv-unified` auto/pin isolation (auto/pin0 5, pin to slot 1 full 3058); concurrent two-slot and 4-slot
  `--kv-unified` smoke with a splice logged; mmproj text-only reuse (183 vs 3236 off) and real image 200.
* Cross-arch: gfx1151 (`halo`, Qwen3.5-4B) gate **PASS 16/16** (mmproj/faults skipped) and gfx1100 (`fingon`,
  Qwen3.5-9B) gate **PASS 16/16** (mmproj/faults skipped); both builds clean.  (Gemma4-E4B on gfx1100 cannot
  construct the synthetic byte-preserving split -- non-byte-level tokenizer, the documented assumption.)
* `gate-tool-text.sh` 55 passed / 0 failed (1 skipped --no-faults); `gate-park-idle-slots.sh`,
  `gate-ckpt-reuse.sh`, `gate-kv-admit.sh`, `gate-cache-ram.sh --quick`, `gate-prefill-fairness.sh`,
  `gate-prefill-duty.sh` all PASS; `gate-prefill-logits.sh` 0.000017 / 99.922 %; coherence 1 GPU `1c5d32ac537d`
  and 3-GPU tensor `7e6229b260f6` == r543.
* `validate-set.sh` OK; whole-set `all` build clean; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` ok;
  `check-offline-tests.sh` PASS on the third run (first two hit the known random-fixture `kimi-k3-moe.gguf`
  replay nmse 0.000322 > 1e-4; 4 env-exempt).

## Fold

Block `0016` amended (`tools/server/server-context.cpp`, `tools/server/server-task.h`); blocks `0017`-`0300`
replayed strictly; `release.json` re-derived to `v20-8e821c729-r544`.  Docs: `DIAGNOSTIC.md` §63,
`ENVIRONMENT.md` §63, `patches/README.md` 261216.003 + block `0016`, `CONTRIBUTORS.md` (PR #512, `register`),
`INVARIANTS.md` r544, `MANIFESTS.md` gate 71, `scripts/README.md`, `beta/README.md` empty at r544,
`benchmarks/2026-12-16-pr512-server-text-reuse.md`.
