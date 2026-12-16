# PR #512 (`server-text-reuse`) — gate and cross-arch record (r544, 2026-12-16)

Delivery tree `7aa151c31237d1d3a65e489fcd8a9b259d15da31` (derived tip `cb2f1bc26`, base `8e821c729`), block
`0016` amended.  Submission archived at `archive/work/server-text-reuse/`.

## Primary box (gfx1201, ROCm 10.2)

`scripts/gate-server-text-reuse.sh` (gate 71), `Qwen3.5-4B-Q8_0` + `mmproj-F16`, 1 GPU and 3-GPU `-sm tensor`:

* **PASS 20/20** with GPU fault journal clean in both splits.
* split re-send: 183 tokens evaluated (new tail 183) vs 3236 under `LLAMA_SERVER_TEXT_REUSE=0`; `text reuse: token
  prefix` line only on the default arm.
* special-token guard: plain-text `<tool_call>` cached vs re-sent special token evaluated 3235 (> tail 183) in
  both arms.
* `cache_prompt:false` purity: canonical 3053 tokens, identical greedy text and first-token logprob
  `-1.7692945003509521` in both arms.
* invalid token `[999999999, 100]`: HTTP 400 and server alive in both arms (submitted pre-fix build aborted with
  `std::out_of_range` in `align_task_tokens`).
* `n_cmpl:2`: both completions HTTP 200, no abort.
* 2-slot `--no-kv-unified`: auto/pin-0 spliced (5), pin to slot 1 full canonical (3058); concurrent pair both 200.
* 4-slot `--kv-unified`: all four concurrent requests 200, clean log, splice logged.
* mmproj: text-only split 183 vs 3236 off; real image request HTTP 200 with content.

Other gates on the same tree: `validate-set.sh` OK; whole-set `all` build clean; `check-shlib-symbols.sh` 16/16;
`check-gen-docs.sh` ok; `check-offline-tests.sh` PASS on third run (first two hit the known random-fixture
`kimi-k3-moe.gguf` replay nmse 0.000322 > 1e-4); coherence 1 GPU `1c5d32ac537d`, 3-GPU tensor `7e6229b260f6`
(== r543); `gate-prefill-logits.sh` mean KLD **0.000017** / same-top-p **99.922 %**; `gate-tool-text.sh` 55
passed / 0 failed (1 skip no-faults); `gate-park-idle-slots.sh` PASS; `gate-ckpt-reuse.sh` PASS;
`gate-kv-admit.sh` PASS; `gate-cache-ram.sh --quick` PASS; `gate-prefill-fairness.sh` PASS;
`gate-prefill-duty.sh` PASS; GPU journal clean.

## Cross-arch

Both remote boxes were checked out at r543 tree `eb1af7e3`, applied the r543->r544 server diff and built
`llama-server` cleanly:

* **gfx1151 (`halo`)**, `Qwen3.5-4B-Q8_0`: gate 71 **PASS 16/16** (2 skipped: `--no-mmproj`, `--no-faults`).
* **gfx1100 (`fingon`)**, `Qwen3.5-9B-Q8_0`: gate 71 **PASS 16/16** (2 skipped).  An earlier run on Gemma4-E4B
  could not construct the gate's synthetic byte-preserving split (non-byte-level tokenizer; the submission's
  documented byte-level-BPE assumption) -- not a code defect.
