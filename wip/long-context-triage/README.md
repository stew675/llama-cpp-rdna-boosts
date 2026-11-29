# long-context-triage -- a raw-`/completion` EOS on an instruct model is a completion, not a prefill defect

> **OPEN as a record and a tool.**  Nothing in `patches/`, no block, no gate change, no knob.  It exists because
> GitHub issue #398's long-context investigation (and most of the EOS table in
> [`ggml-org/llama.cpp#30884`](https://github.com/ggml-org/llama.cpp/issues/30884)) was chasing a false positive,
> and the repo needs the mechanical triage rule so it cannot cost another day.

## The finding

On 2026-11-29 this repo reported, then withdrew, a "reproduction" of the upstream long-context corruption on
gfx1201.  What was actually measured:

* a **raw `/completion`** of a `Qwen3.8-27B` instruct model whose prompt ends
  `Question: ... Reply with only the codename, nothing else.` returns `stop=eos`, `n_gen=1`, empty text;
* the same bytes through **`/v1/chat/completions`** answer `AMBERFROST9317` at every length;
* the outcome flips with prompt length (9,991 EOS, 19,963 answers, 29,935 EOS, 49,879+ EOS), so it produces a
  "band map" that moves with the batch size and between builds - the exact shape of a kernel length band;
* the token-0 distribution is well-formed, not garbage: EOS at `p ~ 0.99` with the runner-up 4-8 nats behind
  (table below).  A real corruption shows repeated garbage or **null** logprobs (NaN logits), which DanoPTT's
  Flash-Next arm and qze1ov's gfx1100 arm both have.

So: the instruct model ends its turn.  There is no defect in the prefill, on stock upstream or on this delivery.

## Evidence (this box: 1 x R9700, gfx1201, ROCm 10.2, delivery r382 / base `919794500`)

`Qwen3.8-27B-UD-Q4_K_M`, `-ngl 99 -c 100000 -b 2048 -ub 288 -fa on -ctk f16 -ctv f16 --fit off`, the upstream
report's prompt generator verbatim (`gen-prompt.py`), `temp 0`, `top_k 1`, `cache_prompt: false`.

| build | prompt_n | raw stop | raw n_gen | raw token-0 logprob | raw top-3 logprobs | chat finish | chat content |
|---|---:|---|---:|---:|---|---|---|
| app (r382) | 9,991 | eos | 1 | -0.16368 | [-0.164, -1.977, -5.548] | stop | `AMBERFROST9317` |
| app (r382) | 29,935 | eos | 1 | -0.48798 | [-0.488, -0.96, -6.494] | stop | `AMBERFROST9317` |
| app (r382) | 49,879 | eos | 1 | -0.006239 | [-0.006, -5.525, -6.453] | stop | `AMBERFROST9317` |
| app (r382) | 87,472 | eos | 1 | -0.003935 | [-0.004, -5.681, -8.611] | stop | `AMBERFROST9317` |
| **stock base `919794500`, no patches** | 87,472 | eos | 1 | -0.009597 | [-0.01, -4.808, -7.133] | stop | `AMBERFROST9317` |

The raw `/completion` sweep that produced the "band map" (stock base, same flags, paragraph count N):
EOS at N = 100 (9,991), 300 (29,935), 400 (39,907), 500 (49,879), 600 (59,851), 651 (64,936), 657 (65,536),
665 (66,326), 767 (76,502), 877 (87,472); text at N = 20 (2,010) and 200 (19,963).  DanoPTT reported the
identical map for N = 100/200/300 and the same token-0 logprob at N = 100 (`-0.011`) on 2026-10-20, together with
the chat-endpoint control that answers at every length; tw-cook's "bands at 1/10 the length" is that same map.
Our token-0 logprob at 87,472 differs slightly between stock (`-0.009597`) and the app (`-0.003935`) because the
delivery's kernels take a different numeric path; that is a near-tie on an out-of-distribution completion, not a
fault.

Arms that were run against this artifact before it was identified, and are therefore **not** evidence about any
kernel (kept only so nobody repeats them): `GGML_CUDA_FA_WMMA_256=0` (tile), a functional revert to the pre-`#31617`
non-sync HIP shuffles, `GGML_CUDA_GDN_CHUNKED=0`, `GGML_CUDA_FA_MASK_SKIP=0`, and `-ub 4096 -b 8192`.  Each either
changed nothing or only moved the near-tie.

## The rule

**A long-context "corruption" claim is only a bug when it reproduces through the endpoint that is correct for the
model.**

* An **instruct** model must be driven through `/v1/chat/completions` (or `llama-cli`'s chat mode): the template is
  part of the computation.  A raw `/completion` that stops with EOS is a completion, not a defect.
* A **base** model written for continuation (the Flash-Next L1 arm, a document continuation) may use raw
  `/completion`, but then an EOS is not the failure mode: the real signature is repeated garbage (`//////`) and/or
  **null** logprobs (NaN logits).
* A length sweep must vary the **pipeline** (endpoint, template, ubatch/batch) as well as the token count, or it
  reports template behaviour as a "band".

## The tool

```bash
# a sweep on the upstream report's shape (instruct model, so the chat endpoint is the oracle)
./check-long-ctx-triage.sh                       # N = 100 200 300 500 877, our build
./check-long-ctx-triage.sh --server ~/llama-scratch/build-base/bin/llama-server --n "877"
./check-long-ctx-triage.sh --n "100 300 500 877" --keep evidence/app
```

Per length it sends the prompt both ways and prints the pair, then one verdict line.  Exit 0 when every
chat-endpoint length answered (any raw EOS above it is the template), 1 when a chat length failed (a real candidate:
keep the log and bisect the kernels on that length), 2 on a setup error.  It starts one server, uses
`cache_prompt: false`, reads and writes no heat map, sets no diagnostic env, and touches no tree.

## What it proves, and what it does not

Proves: the EOS class is not a defect, on stock base and on this delivery, at every length measured.

Does not prove: that gfx1201 is clean for the **real** class.  Nobody has reproduced the `//////`/NaN signature on
gfx1201 on Linux, this box included, so "clean" here means "not reproduced".  DanoPTT's instance is real (null
logprobs, `/` repeated) and remains his build's to bisect; qze1ov's is real on gfx1100 and bisected to `#31617`.

## The mistake, recorded

Two comments were published on issue #398 claiming we had reproduced the corruption (one on the delivery, one on
the unpatched base).  Both were wrong and both were withdrawn within the day with the chat-endpoint evidence:
`#issuecomment-7260216074`.  The failure was not the measurement, it was the triage: the control that disproves it
was already in the upstream issue, posted by the reporter himself in October, and it was not run first.  That is
exactly what this directory exists to mechanise.

## Integration after the rebase (owed, not done here)

* move `check-long-ctx-triage.sh` to `scripts/` and `gen-prompt.py` beside it (or to `prompts/` if it is treated as
  a shipped prompt, which it should not be: it is a generator, not a recorded prompt);
* a `scripts/README.md` row (a **check**, not a gate: it runs a server for minutes and needs the 27B model);
* an appended `INVARIANTS.md` entry (the rule, the numbers above, the `rNN` of the landing);
* a `WORKLOG.md` entry at the cut, and this directory's record closed or kept per the WIP rule.
