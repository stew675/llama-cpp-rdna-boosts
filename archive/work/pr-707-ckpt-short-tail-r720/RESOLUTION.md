# PR #707 resolution -- context-checkpoint short-tail opt-in (`LLAMA_SERVER_CKPT_SHORT_TAIL`, r720, 2026-12-31)

**Submission.** Contributor PR #707 (`@briansp2020` / Brian, branch `wip/ckpt-short-tail-r713`),
one patch cut against r713 (also applying to r714 and cleanly to r719): +12/-1 in
`tools/server/server-context.cpp`.  Merged into `main` (`1e6f8fdb`) for the formal merged-PR
acknowledgement and the submission moved here (no stub); the contributor's `README.md`, patch and `logs/`
are preserved unedited.

**What it does.** On a hybrid/recurrent (or SWA) model with context checkpoints enabled, the server stops
4 tokens before the end of every prompt to create a checkpoint, so those last 4 tokens run as a forward pass
of their own (plus the state copy).  `LLAMA_SERVER_CKPT_SHORT_TAIL=K` skips that break when the prompt batch
starts with at most K prompt tokens left (`K` unset or `0` = off; the contributor shipped opt-in default 0).
The tokens run in one pass, no checkpoint is created for a fresh short prompt, and a cached prefix + short
tail creates one at the start of the tail.  Not after an `mtmd` chunk in the same fill (that batch takes no
checkpoint anyway; the break is kept there).  The prompt's chunking is then identical to
`--ctx-checkpoints 0` for those prompts, so greedy text can move (documented by the contributor: a chunking
change, the same class as a different `-ub`).

**Assessment -- accepted; idea and claims verified, polish applied.**

* **Mechanism/correctness verified** on local r719 tree: the condition uses the fill-start remaining count
  (`slot.task->n_tokens() - n_prompt_start`), `has_mtmd` preserves the mtmd arm, and the checkpoint positions
  are right (fresh short prompt: no checkpoint; cached prefix + short tail: checkpoint at the start of the
  tail; over-threshold prompt: unchanged split and checkpoint at `n - 4`).
* **Timing claim confirmed** (Qwen3.5-4B Q8_0 1 GPU, Qwen4-35B-A3B Q4_K_M 2-GPU `-sm tensor`, Qwen3.5-9B
  Q8_0 gfx1100): short-prompt median prompt time roughly halved (23.2 -> 10.1 ms = 2.30x on the Qwen3.5-4B
  gate; 29.1 -> 13.5 ms = 2.15x on 9B gfx1100; 46.1 -> 24.0 ms = 1.92x on 4B gfx1151); prompts over the
  limit unchanged (84/168/487/1344-token prompts flat; the 270-token gate prompt keeps the split).
* **Text claim verified**: on Qwen4-35B-A3B Q4_K_M 3 of 4 short prompts differ from stock (`=0`) and are
  byte-identical to stock `--ctx-checkpoints 0`; on Qwen3.5-4B the gate's three short prompts are identical
  across all arms and the opt-in matches `--ctx-checkpoints 0`; long prompts unchanged.
* **The unexplained 1-in-48 flip** at 3.8K tokens (where the change is inert) is **not a change defect**: with
  the repo's required `ROCBLAS_USE_HIPBLASLT=0` pin, 5 fresh server starts x 3 requests on a 4326-token
  Qwen4 prompt read one hash in both arms (and both hashes equal `1e4d0e539d5f9054`).  The contributor's
  `run.sh` does not pin hipBLASLt; this is the documented §44 library lottery, not the patch.
* **Delivery polish (maintainer-approved 2026-12-31):** env var renamed `LLAMA_SERVER_CKPT_SHORT_TAIL` (the
  server namespace); **opt-in default OFF** kept by maintainer decision (it changes greedy output by default
  on short prompts; `ENVIRONMENT.md` §88, pointer `DIAGNOSTIC.md` §88); new gate **97**
  `scripts/gate-ckpt-short-tail.sh` (default == `=0`, `=64` skips the `n - 4` checkpoint, short text ==
  `--ctx-checkpoints 0`, over-threshold text/checkpoint unchanged, >= 1.3x short-prompt timing, GPU journal
  clean); numeric register row `r720-ckpt-short-tail` (`opt-in`, server-side top-vocab probe: mean KLD
  0.000503 / same-top-p 100.000 % over 12 short prompts on Qwen3.5-4B -- `llama-perplexity` does not use
  server context checkpoints, so no `gate-prefill-logits.sh` point reaches this code); no block
  added/renumbered/retired, `0300` unchanged, no TODO/option/`#define`.

**Integration.** PR #707 merged into `main` (`1e6f8fdb`), submission archived here; adapted patch committed
on the fork (`ddd9e2450`, tree `ee521a90307f4ad5ff54811cfc36ea1d8a8a613f`) and folded by
`scripts/fold-into-blocks.py --fix-whitespace` onto r719 (`base` `96585a55b`, old tip `d962316b2`): block
**`0019`** (last-touch owner of `tools/server/server-context.cpp`; feature layer `0016`).  Release
`v20-96585a55b-r720` (tree `ee521a90307f4ad5ff54811cfc36ea1d8a8a613f`, derived tip `31760a518`).

**Validation (tree `ee521a90307f4ad5ff54811cfc36ea1d8a8a613f`, derived tip `31760a518`).**
`validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32,
block syntax 73 within 76, rung 0 unexplained / 0 moved / 1 new, hub churn 0, credit 67 handles / 284 rows /
0 debt, numeric register 117 rows); whole-set `all` builds rc 0 on gfx1201 (`soar`), gfx1100 (`fingon`) and
gfx1151 (`halo`); `check-shlib-symbols.sh` 16/16 all three; `check-gen-docs.sh` OK all three;
`check-offline-tests.sh` PASS (4 environment-exempt) all three; gate 97 `gate-ckpt-short-tail.sh` **PASS** on
all three (2.30x / 2.15x / 1.92x short-prompt speedup, default == kill switch, =64 ==
`--ctx-checkpoints 0`, over-threshold prompt steady, clean journal); `gate-ckpt-reuse.sh` PASS (keep 3,
created 5 < 8, A1-A4 text identical, clean journal); `gate-server-text-reuse.sh` 20/20;
`gate-park-idle-slots.sh` PASS; `gate-kv-admit.sh` PASS; `gate-cache-ram.sh --quick` PASS;
canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; MTP four-axis Protocol A `none == draft-mtp`
all axes (R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`;
draft-mtp generation 204.8 / 191.1 / 228.8 / 252.6 t/s); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8`
rc 0 (27B Q8_0, 3-GPU tensor, q8_0 KV, TG 32.48 / 140.54 / 224.80 t/s); coherence 4B Q8_0
`111 chars sha=7e6229b260f6` (1-GPU layer and 3-GPU tensor), fingon 9B `116 chars sha=0fcee4c7c9cb`, halo 4B
`111 chars sha=7e6229b260f6`; `gate-optional-build.sh` SKIP (0 optional); `build-containers.sh --check-module
--force` 11/11 arches; GPU journals clean on all three boxes.  Not run: NVIDIA/CUDA (no host); the
contributor's exact 2x R9700 Nano/Qwen4 timing table (recorded as theirs in
`benchmarks/2026-12-31-pr707-ckpt-short-tail.md`; our Qwen4 Q4_K_M short-prompt timing reproduced the ~2x
direction locally).
