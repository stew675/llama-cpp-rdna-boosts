# The qwen4exp MTP h-norm form (GitHub issue #454, r461)

The MTP draft head's hidden input is a `hc*n_embd` row.  Its RMS norm can be taken two ways and the delivery now
ships **both**, grouped by default:

* **whole-width**: one RMS over the whole `hc*n_embd` row, then the `[hc_dim]` gamma.  Upstream `0a069810e`
  (#33778), the form vLLM and SGLang use; what the delivery shipped from r450 (D203) to r460.
* **grouped**: one RMS per hyper-connection stream, then the same `[hc_dim]` gamma over the flattened row --
  `build_hc_mix`'s normalisation of a hyper-connection input.  The delivery's own form before D203.

`LLAMA_MTP_HNORM_GROUPED=0` selects the whole-width form; the default is grouped.  The arm taken is logged once at
`-lv 4` as `qwen4exp_mtp_hnorm_grouped: MTP h norm: ...`.

## Why it is a switch and not a fix

The norm sits on the **draft's own** hidden input.  A different form proposes different drafts; the target still
verifies every token against its full vocabulary, so no accepted token can change.  What moves is **draft
acceptance**, and therefore decode speed.  That has two consequences, both of which this record rests on:

1. **No text gate can see the choice.**  Every arm below reads one hash per row across both forms *and* across
   `--spec-type none`, which is a purity statement about the target and a vacuity statement about the gate: a text
   comparison alone "passes" a dead switch.
2. **Which form wins belongs to the head FILE.**  The reporter's Flash-Next head preferred grouped; their *older*
   Qwen4 head preferred whole-width; with the current Unsloth head they read the two as neutral.  Two heads on this
   box prefer grouped, which is why grouped became the default, not because one form is correct.

## Method

* Box: 3x R9700 (gfx1201), ROCm 10.2, delivery tree `v18-8e821c729-r461`, `-sm tensor`, `HIP_VISIBLE_DEVICES=0,1,2`.
* `llama-cli`, greedy (`--temp 0`), `--seed 42`, `--single-turn --no-display-prompt`, MTP `--spec-draft-n-max 3`,
  `-n 3000`, `-b/-ub 1024`, bf16 KV, `ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load`,
  `OMP_WAIT_POLICY=PASSIVE`.
* Four axes, prompts as shipped (`prompts/`): **R** `reasoning.txt` (`--reasoning on`), **P** `prose-rdna-boosts.txt`,
  **C** `code-python.txt`, **K** `recall.txt` (`--reasoning off` for P/C/K).
* Each arm is **two runs**: a clean run (no `-lv`) hashed with `scripts/extract-generated.py`, and an `-lv 4` run for
  the `draft acceptance` / `acc per pos` census.  Interleaved: for each axis the two forms run back to back.
* t/s is the `Generation:` rate of the clean run.  The box was not fully idle (a desktop session), so treat the
  percentages as the direction and the acceptance counts as the number.

Models: **Flash-Next GSQ-RCO-IQ3_S** with its shared `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` head
(`--ctx-size 32768 --n-cpu-moe 40 --limit-host-experts mirror`), and **Qwen4-35B-A3B Q8_0** with its in-GGUF MTP head.

## Flash-Next GSQ-RCO-IQ3_S (shared Q8_0 MTP head)

| axis | whole-width t/s (acceptance, mean len) | grouped t/s (acceptance, mean len) | decode |
|---|---|---|---|
| R | 93.2 (0.48579, 2.46) | 98.0 (0.52742, 2.58) | +5.1 % |
| P | 118.3 (0.72178, 3.17) | 123.7 (0.77410, 3.32) | +4.6 % |
| C | 137.5 (0.88352, 3.65) | 139.7 (0.91079, 3.73) | +1.6 % |
| K | 152.5 (0.99200, 3.98) | 152.3 (0.99200, 3.98) | -0.1 % |
| **mean** | **125.4** | **128.4** | **+2.4 %** |

`acc per pos`, whole-width -> grouped: R (0.681, 0.464, 0.311) -> (0.714, 0.503, 0.364); P (0.836, 0.720, 0.609) ->
(0.889, 0.767, 0.666); C (0.948, 0.883, 0.818) -> (0.960, 0.910, 0.859); K unchanged (0.992, 0.992, 0.992).

Target text, one hash per axis across **both forms**: R `12038 chars sha=c1d34b08ebf8`, P `6426 chars
sha=a45859dfe89e`, C `12480 chars sha=29b98ee7044c`, K `2174 chars sha=a87c4318b649`.

## Qwen4-35B-A3B Q8_0 (in-GGUF MTP head)

| axis | whole-width t/s (acceptance, mean len) | grouped t/s (acceptance, mean len) | decode |
|---|---|---|---|
| R | 143.1 (0.56213, 2.69) | 147.4 (0.58181, 2.75) | +3.0 % |
| P | 154.6 (0.66369, 2.99) | 160.1 (0.69585, 3.09) | +3.6 % |
| C | 193.4 (0.88316, 3.65) | 196.2 (0.88429, 3.65) | +1.4 % |
| K | 209.5 (0.99200, 3.98) | 210.4 (0.99200, 3.98) | +0.4 % |
| **mean** | **175.2** | **178.5** | **+1.9 %** |

`acc per pos`, whole-width -> grouped: R (0.752, 0.541, 0.393) -> (0.779, 0.554, 0.412); P (0.795, 0.652, 0.545) ->
(0.834, 0.687, 0.567); C (0.953, 0.888, 0.808) -> (0.952, 0.889, 0.811); K unchanged (1.000, 0.992, 0.984).

Target text, one hash per axis across both forms: R `11094 chars sha=0d19e2033537`, P `2036 chars
sha=5e8c4b72151e`, C `12403 chars sha=f97666600534`, K `2174 chars sha=a87c4318b649`.

The K axis hash `a87c4318b649` is the same on both models, which is the expected shape for a verbatim-recall prompt
(and a second, model-independent check that neither arm changed the target's output).

## Cross-arch, and the single-device caveat

`scripts/gate-mtp-hnorm.sh` was also run on the two other boxes, to prove the switch is not an RDNA4-only mechanism
(its checks are mechanism + text + non-vacuity; it does not grade a winner):

| box | model | plain == default == kill switch | default arm | `=0` arm | acceptance grouped / whole-width |
|---|---|---|---|---|---|
| gfx1201 3x R9700 | Qwen4-35B-A3B Q8_0 | `3304 chars sha=0f1a0999e3a1` | grouped | whole-width | 0.58755 / 0.59048 |
| gfx1201 3x R9700 | Flash-Next GSQ-RCO-IQ3_S + shared Q8_0 head | `10507 chars sha=ad5dd88a1e01` | grouped | whole-width | 0.72966 / 0.68650 |
| gfx1100 1x 7900 XTX | Qwen4-35B-A3B UD-IQ4_NL | `5902 chars sha=0ea4bb41e70a` | grouped | whole-width | 0.47864 / 0.51331 |
| gfx1151 1x Strix Halo | Qwen4-35B-A3B UD-IQ4_NL | `4931 chars sha=5156ecea2052` | grouped | whole-width | 0.43025 / 0.45739 |

**The caveat those last two rows carry.** They are the gate's arm (`-n 300`, ONE device), and there the whole-width
form reads slightly AHEAD on both RDNA3 boxes while the four-axis arms at `-n 3000` on 3 devices read grouped ahead
on both models.  Two differences at once, and this record cannot separate them: a 300-token arm is the sampling
window the methodology warns about (its own Qwen4 arm read the two forms 0.58755 / 0.59048, i.e. almost equal), and
1 device is not the shape the default was decided on.  What is certain either way: no arm moved a token, and the
switch is one variable.  A single-device user who wants to know for their own head should run the four-axis arms on
their own box rather than trust a default that was tuned on three cards.

## What this does not settle

* **The head file decides.**  The Qwen4 head on this box was refreshed on the measurement day and reads acceptance
  0.992 on the recall axis where the D203 record read 0.689 on the same model and shape; the two records are not
  comparable, and a head that prefers whole-width is one `LLAMA_MTP_HNORM_GROUPED=0` away.
* **A single prompt is a sample.**  The gate's own short arm (`-n 200`) read the two forms nearly equal (grouped
  0.58755 against whole-width 0.59048), which is why the default was decided on the four-axis protocol at `-n 3000`
  and why the gate's non-vacuity check only asserts that the two forms *differ*, not which is ahead.
* **Not measured:** a Windows/HIP box, a non-RDNA backend, or the two-arm server (withdrawn, `wip/`).  The choice
  is in `src/models/qwen4exp.cpp` only, so it is arch-neutral code, but the *direction* of the win is a property of
  the head and of the box.

## Reproduce

```bash
# the gate (gate 61): default == grouped, LLAMA_MTP_HNORM_GROUPED=0 == whole-width, text identical across
# plain / default / kill switch, and the two forms' acceptance differ
./scripts/gate-mtp-hnorm.sh                                   # Qwen4-35B-A3B Q8_0 by default
MTP=/llm/models/Qwen3.8/Flash-Next/GSQ-RCO-IQ3_S/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
MODELS_EXTRA=/llm/models/Qwen3.8/Flash-Next/GSQ-RCO-IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
EXTRA="--n-cpu-moe 40 --limit-host-experts mirror" CTX=32768 ./scripts/gate-mtp-hnorm.sh

# the four-axis arms: llama-cli as in Method, with and without LLAMA_MTP_HNORM_GROUPED=0, one axis per prompt
```

`scripts/gate-mtp-hnorm.sh` is the gate; `DIAGNOSTIC.md` §3 documents the switch; `INVARIANTS.md` r461 records the
rule (a draft-side form can never move a token, so acceptance is the only oracle).
