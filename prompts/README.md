# Test prompts (versioned)

Fixed, hash-stable prompts used by the delivery's decode/MTP/coherence gates.

Why this directory exists: throughput, acceptance and "plain == `draft-mtp`" results are only
comparable if the prompt is identical. Pasting a prompt into an issue, or letting it drift, makes the
numbers unreproducible. Every prompt here is a committed file with a recorded size, token count and
**sha256**; a reported result is only valid against the hash it names.

## Rules

* **Never edit a shipped prompt in place.** Its sha256 is a contract. If a prompt must change, add a
  new file (bump a `-v2` suffix if it is a revision of an existing one) and record the new hash.
* Reference prompts by path *and* hash, e.g.
  `prompts/prose-rdna-boosts.txt (sha256 fabdec65…, 16074 B)`.
* Prompts are plain UTF-8 text, one per file, no BOM, `\n` line endings.

## Prompts

| file | bytes | tokens¹ | sha256 | used for |
|---|---:|---:|---|---|
| `prose-rdna-boosts.txt` | 16074 | 5246 | `fabdec65f5859e5508cc863a6e5f976706d5a770bb53eb1b406dc5aee3667727` | the issue-#30 reproduction: dense 27B `plain`/`draft-mtp n3`/`n7` throughput + acceptance + text purity, and the same gate on qwen4exp. Long English prose so the model has room to generate a multi-hundred-token greedy continuation. |
| `reasoning.txt` | 1689 | 385 | `242f5e6f2ba2b925cf218fc02bd69ac00b815d2e09f1897f7c037ba1f621bf4b` | reasoning workload (the **R** axis of the adaptive-MTP sweep): a constrained scheduling puzzle that induces a step-by-step derivation. |
| `code-python.txt` | 2025 | 533 | `53da7f2387e36baf6300b40262f1e17550fc96f2fd32a9da08ee453bc35f9b65` | code-generation workload (the **C** axis): a fixed set of Python implementation tasks. Highly predictable output, so acceptance is higher than prose. |
| `recall.txt` | 2001 | 551 | `4e11ce3c7369cee37932f545215d72a2750452405a7307060d63f119af6897cb` | verbatim-recall workload (the **K** axis): a distinctive passage to reproduce character for character. The highest-acceptance workload, and the one where the adaptive controller drafts deepest. |
| `code-reasoning-mixed.txt` | 1226 | 296 | `97a4caa79355e12f10209e2545587dcc4c6a19087285c91679e1df5a5813d18f` | **phase-switching** probe (added 2026-09-15): ten tasks, each asking for two or three paragraphs of design reasoning *then* a short snippet, so the generated stream alternates code ↔ reasoning and the adaptive controller must drop back to a low depth after a productive code phase. The workload a real coding assistant produces, and the one a slow-dropping controller loses on. |
| `gate/cublas-residency-page.png` | 9676 | n/a | `9a244ea1ccb259588f0c258547906251fece5e799687e786a00ebdbf3a2cf089` | **gate input, not a prompt** (added 2026-12-12, r496): the image `scripts/gate-cublas-residency.sh` (gate 66) hands `llama-mtmd-cli` so the vision tower really runs.  It has to be an IMAGE because the vision encoder's f16/bf16 GEMMs are what reaches cuBLAS on every arch, which is the residency the gate grades; a text-only arm cannot be forced there at runtime.  Committed once, never regenerated (768x512, PIL default bitmap font, six lines of text). |
| `long-context-70k.txt` | 249925 | 58691 | `6e18a30fa2c4b07611c4206b08026697b484c27e6d99127bd7e362cdda7afeb9` | **long-context coherence** (added 2026-12-10, r467): twelve whole wikitext-2 articles (~250 KB of real English prose) followed by one instruction -- summarise in ~180 words, then name the claim a careful reader would question most.  It is a COHERENCE oracle, not an identity one: a long prefill plus a 200-300 token greedy continuation is where a broken transport, a misplaced cache or a corrupted collective shows as off-topic text, a repetition loop, or a failure to name passages that are in the prompt.  The reference answer names all twelve articles and then cites one specific internal contradiction, so both halves are checkable by reading.  Built from `/llm/models/wikitext-2-raw/wiki.test.raw` (a paragraph-boundary cut at 250 000 B) + the instruction; token count on the Qwen3.8-27B tokenizer. |
| `fa-family-switch-gemma4-26B-A4B.txt` | 64864 | n/a | `f698f20a8171e9daecfcc40938868f2abf35f0ce06661167ef5a7ea9faf74724` | **KLD corpus** (not a prompt): the prefill-logit gate's `--family-switch` point, `--ctx 2048 --chunks 10`. The model's own in-domain continuations (six greedy answers, `--temp 0 --seed 42`, wrapped in the gemma chat template), so gemma-4-26B-A4B has base PPL 2.65 instead of 607 on wikitext — inside the gate's calibrated domain, which is what makes a tile→WMMA family switch decidable (`GREEDY-PURITY.md` §46). Generated 2026-10-21 from the six task prompts recorded in `archive/work/fa-rdna3-head512-purity/RESOLUTION.md`; it is a *shipped artefact*, never regenerated. |
| `kld-corpus-35b-in-domain.txt` | 92892 | n/a | `0818e79e012ed7e47b5d047120aa71d84d06048beb3e58921e6b9de77e5f2596` | **KLD corpus** (not a prompt): the `--family-switch` point for Qwen3.6-35B-A3B, `--ctx 2048 --chunks 7`.  The model's own greedy answers (`-n 4500 --temp 0 --seed 42 --reasoning off --ignore-eos`) to six technical prompts, wrapped in the Qwen chat template, so the base PPL is **1.43** instead of 5.82 on wikitext — inside the gate's calibrated domain, which is what makes the block-06 F32 GEMM family switch decidable (`GREEDY-PURITY.md` §47).  Generated 2026-10-21 (r104).  It is a *shipped artefact*, never regenerated in place.

¹ Token count from `llama-tokenize` on the Qwen3.8-27B tokenizer (a different tokenizer will differ; the
**byte size and sha256** are the stable identity, not the token count).

The file's content is the delivery repo's own documentation; it is deliberately stable once committed
and is *not* regenerated when the docs change. If a fresh prose prompt is wanted, add a new file.

**Acceptance and MTP throughput depend on what the model is generating.** Code and other highly
predictable output accept more than generic prose, so a stock-vs-patched MTP comparison is only
meaningful between runs that use the *same* prompt file. Two builds measured on two different prompts
are not comparable, no matter how identical the binaries are.

The four prompts above are the four axes the adaptive-MTP gate uses: **R** (reasoning), **P** (prose),
**C** (code) and **K** (verbatim recall). Run all four when judging an adaptive-MTP change, since the
adaptive controller's behaviour (and therefore the throughput) is a function of the workload's
acceptance rate. Recorded results: `benchmarks/2026-09-13-adaptive-mtp-4-axis.md`.

`code-reasoning-mixed.txt` (2026-09-15) is a fifth, orthogonal probe: it is the **phase-switching**
gate. Its throughput is *maximal* at the floor (`--spec-type draft-mtp-adaptive
--spec-draft-n-min-adaptive 3 --spec-draft-n-max 3` = 64.3 t/s on the 2-card Q8_0 cell, falling
monotonically to 50.0 at depth 12), so it is the prompt that punishes a controller which is slow to
drop after a code phase. Judge an adaptive change on it in addition to the four axes above; recorded
results are in `archive/work/adaptive-mtp-ceiling-scaling/bucketed-port/README.md`.

## The `kld-corpus-*` files (how they are made)

A `kld-corpus-*` file is **not** a prompt: it is the *point* the prefill-logit gate's family-switch mode
measures at (`scripts/gate-prefill-logits.sh --family-switch --corpus <file> --ctx 2048 --chunks 10`).  A
family switch can only be judged at a point the model is confident about, and raw wikitext is not one for a
reasoning model (`GREEDY-PURITY.md` §46): the corpus is therefore the model's **own** continuations, which
takes the base PPL from 607 to 2.65 (gemma4) and from 5.82 to 1.43 (35B-A3B).

Recipe (used for both files, 2026-10-21):

```bash
# one greedy answer per prompt, wrapped in the model's chat template, concatenated in order
llama-cli -m <model> -ngl 99 -fa on -t 8 -n 4500 --temp 0 --seed 42 --reasoning off \
  --ignore-eos --no-display-prompt --single-turn -p "<chat template>user\n<PROMPT><end>\n<assistant>\n"
```

The six prompts behind `kld-corpus-35b-in-domain.txt` (recorded here so it can be rebuilt and hash-checked):
the history of theatre in London; how a modern CPU cache hierarchy works; tuning GPU matrix-multiplication
kernels; the water cycle on a fictional two-moon planet; European railway signalling systems; and how a
compiler turns a loop into vector instructions.  The gemma4 file's six task prompts are recorded in
`archive/work/fa-rdna3-head512-purity/RESOLUTION.md`.

A shipped corpus is **never edited in place** (its sha256 is the identity of every measurement made at that
point); a new point is a new file.

## Usage

> **Set `--reasoning` explicitly, and run the gate long (2026-09-13).**
>
> * **Reasoning.**  Qwen3.8 emits a thinking trace for instruction-like prompts by default, so
>   `-f prompts/code-python.txt` at the template default produces a reasoning trace, not code, and the
>   prose prompt is answered as a request.  The four-axis gate uses `--reasoning on` for `reasoning.txt`
>   and `--reasoning off` for `prose-rdna-boosts.txt`, `code-python.txt` and `recall.txt`, so each axis
>   measures its intended content.
> * **Length.**  Use **`-n 3000`** (`-n 2000` floor) for any performance/acceptance number.  A short
>   spot check measures the drafter/controller warm-up: the code axis at adaptive ceiling 12 read -5%
>   vs fixed `n3` at `-n 256` and +28% at `-n 3000`.  Short runs are fine only for a correctness smoke
>   test (output non-empty, purity), never as a performance verdict.  The prompts are sized for this
>   (code = hundreds of lines, prose = multi-thousand words, recall = a full passage).

```sh
MODEL=/path/to/model.gguf
PROMPT=prompts/prose-rdna-boosts.txt

# verify provenance first
sha256sum "$PROMPT"

# plain decode
build/bin/llama-cli -m "$MODEL" --spec-type none -f "$PROMPT" \
  -n 128 --seed 42 --temp 0 --single-turn --no-display-prompt \
  -c 32768 -b 2048 -ub 2048 -ctk f16 -ctv f16 -fa auto -ngl 99 -lv 4

# MTP verify (draft depth 3 / 7); acceptance is the `draft acceptance = ...` line.
# No -md: the drafter is the MTP head built into the model GGUF (blk.<n>.nextn.*,
# *.nextn_predict_layers).  A separate -md draft model is a different drafter and
# gives different acceptance.
build/bin/llama-cli -m "$MODEL" --spec-type draft-mtp \
  --spec-draft-n-max 3 -f "$PROMPT" \
  -n 128 --seed 42 --temp 0 --single-turn --no-display-prompt \
  -c 32768 -b 2048 -ub 2048 -ctk f16 -ctv f16 -fa auto -ngl 99 -lv 4
```

> **Drafting head:** use the model's built-in MTP head.  Unsloth's Qwen GGUFs carry it at
> `blk.<block_count-1>.nextn.*` (e.g. `blk.64.nextn.eh_proj.weight` with `nextn_predict_layers = 1`),
> and llama.cpp uses it automatically when no `-md` is given.  Do **not** pass the old standalone
> `mtp-*.gguf`: it is a different (older) drafter, and it changes acceptance and throughput.

See `benchmarks/mtp-adaptive-methodology.md` for the full gate.

### Build-validity: text purity

Run plain / `n_max 3` / `n_max 7` with the same prompt, seed and greedy sampler, and hash the generated
text with `scripts/extract-generated.py`.  A correct build is byte-identical across the three (the
multi-token verify batch must compute the same thing as single-token decode); an impure build differs.
Run with `-n 64` and **without** `-lv 4` (the verbose log interleaves statistics lines into the
generated text).

```sh
for spec in "--spec-type none" \
            "--spec-type draft-mtp --spec-draft-n-max 3" \
            "--spec-type draft-mtp --spec-draft-n-max 7"; do
  build/bin/llama-cli -m "$MODEL" $spec -f "$PROMPT" \
    -n 64 --seed 42 --temp 0 --single-turn --no-display-prompt \
    -c 32768 -b 2048 -ub 2048 -ctk f16 -ctv f16 -fa auto -ngl 99 > run.log 2>&1
  scripts/extract-generated.py run.log
done
```

The helper strips llama-cli's backspace (`\b`) stream corrections before slicing the generated span;
a naive `sed`/`grep` slice does **not** reproduce the hashes.

When reporting a result, quote the prompt path + hash, the model file(s) (the drafting head is in the
model; no separate draft file), the build (`git rev-parse HEAD` of the stock base and the applied tree
of the patched arm) and the full command lines.  The issue-#30 reproduction report shows the shape of
that provenance block.
