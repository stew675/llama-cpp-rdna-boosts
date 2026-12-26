# PR #660 resolution -- fused-op probe fixes (r653, 2026-12-26)

**Outcome:** accepted and integrated into existing block `0012` (no block added, renumbered or retired); TODO
#498 retired with option (c) (maintainer decision, 2026-12-26).  The PR branch was merged into `main` first
(`b62af57f`) for the formal merged-PR acknowledgement, then the two commits were folded by line ownership and
the submission directory moved whole here (no stub).

## What shipped

- `src/llama-context.cpp` `resolve_fused_ops()` (block `0012`): the derived kq mask is disabled for
  `LLAMA_ARCH_GEMMA4` when `0 < n_layer_kv_from_start < n_layer()`, logging
  `derived kq mask disabled (Gemma 4 reads the packed mask on the host to prune KV-shared layers)`.
  `llm_graph_input_gemma4_prune::set_input` reads the packed mask on the host to prune token rows before the
  first KV-shared layer; with the derived form nothing consumes the packed mask, it is never allocated, and
  `gemma4.cpp:654` asserts.  This is TODO #498 option (c): restrict the derived path for this shape and leave
  the upstream-owned model file untouched.  Gemma 4 sizes with no shared KV (12B/26B/31B) and every other arch
  keep the derived form.
- The same function caps a fused-op probe graph at `min(probe.n_tokens_per_seq, cparams.n_ubatch)` tokens a
  sequence (previously fixed at `probe.n_tokens_per_seq * n_seqs_probe`).  On a small-`n_ubatch` context the
  derived-kq-mask probe no longer builds a 64-token-a-sequence graph that exceeds upstream `llama_moe_cache`'s
  32-token `max_batch`, which failed context creation in `test-llama-archs -a deepseek2` ("MoE cache,
  non-host").  `n_ubatch >= 64` is unchanged, including the many-stream probe.

## Assessment of the PR's claims

Both claims reproduce on gfx1201 / ROCm 10.2 (r652 tree before the fold):
- `test-llama-archs -a gemma4` aborts at `gemma4.cpp:654`; with the fix it passes 10/10.  The abort is not
  limited to the synthetic fixture: a real Gemma 4 E4B (UD-Q8_0, 18 shared KV layers; E2B was the submitter's
  file and is not in this fleet) aborts in `llama-bench -p 64,512 -n 0` and `llama-cli --ctx-checkpoints 0`
  before the fix and completes after it.  Gemma 4 12B (0 shared layers) keeps the derived mask enabled.
- `test-llama-archs -a deepseek2` stops at "MoE cache, non-host"; with the fix it passes 10/10 on gfx1201 and
  7/7 on gfx1100.  The deepseek2 synthetic non-host fixture does not run on the gfx1151 APU (model load fails
  with `Bad address` there), so gate 35 carries only the `gemma4` regression fixture; the deepseek2 row is
  validated on the discrete boxes.

The submitter's note about running all 192 architectures in separate processes with the `wip/q8-1-key-offset-view`
fix is not needed for this fold and was not run across all 192; the two affected architecture fixtures and the
real Gemma 4 E4B arms were the oracles.

## Validation (tree `e7c9736c7d2ef6f0f177712317d8572eb8104676`, release `v20-9c6a37dab-r653`)

- `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, 0 rung losses, closure 9 within
  ratchet 32, block syntax 74 within 76, hub churn 0, credit 0 debt); whole-set `all` build rc 0 on gfx1201,
  gfx1100 (`fingon`) and gfx1151 (`halo`).
- Gate 35 `scripts/gate-fused-probe-splits.sh`: fixture ladder + new `gemma4` regression fixture PASS; full
  3-device real-model arms PASS (NGPU=3, STEW675-IQ4_NL, DRAFT disabled); GPU journal clean.
- `check-offline-tests.sh` PASS (4 environment-exempt); `check-gen-docs.sh` PASS; `check-shlib-symbols.sh`
  16/16; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (GPU journal clean).
- Coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU `-sm tensor`); gfx1100 9B Q8_0
  `116 chars sha=0fcee4c7c9cb`; gfx1151 4B Q8_0 `111 chars sha=7e6229b260f6`; Gemma 4 E4B `llama-bench`
  `pp64/pp512` and `llama-cli --ctx-checkpoints 0` complete; `test-llama-archs -a gemma4` 10/10 and
  `-a deepseek2` 10/10 on gfx1201 (7/7 on gfx1100).
- Gate 35 gained the `gemma4` fixture in the same change; `MANIFESTS.md` gate 35 detail and `scripts/README.md`
  updated.
