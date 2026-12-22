> **Status: PROMOTED (r598, 2026-12-22) -- folded into block `0013` (`common/speculative.cpp`); `LLAMA_DFLASH_P_CUM` / `LLAMA_DFLASH2_P_CUM` default `0.3` (single device and `-sm layer`), default `0` under a Meta tensor split (`-sm tensor` / `-sm relaxed-tensor`), with `=0` as the kill switch and any (0, 1] value as an explicit override. Archived record only, NOT WIP.**
> **Base**: `v20-6a72ead81-r597`; promoted as `v20-6a72ead81-r598` (tree `a84b920ef45063157dc4101fa6fb61a766ae144c`, derived tip `68863f0af`). See `RESOLUTION.md` for the delivery adaptation and validation.

# speculative: DFlash and DFlash2 drafts stop at a cumulative draft probability, default 0.3 (r593, resubmission of #575)

Resubmission of #575 (first against r578, then r579, now rebased onto r593), with each point of your review addressed (list at the end).

`--spec-draft-p-min` stops a draft at the first token whose own top probability is low. These switches stop it where
the running product of those probabilities along the draft falls below p, so a long block drafts deep only while the
chain stays likely, and the verify batch skips rows the target would most likely reject.

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_DFLASH_P_CUM` | `0.3` | kill-switch (`0` = off), tuning value | `draft-dflash`: stop where the product of the draft sampler's top probabilities falls below p |
| `LLAMA_DFLASH2_P_CUM` | `0.3` | kill-switch (`0` = off), tuning value | `draft-dflash2`, greedy drafting only: the same over the selector's argmax probabilities |

## Which probability it reads (corrected)

It is not the probability that the whole draft is accepted, and the first version said it was:

- Plain DFlash reads `cur_p->data[0].p` after the draft sampler's `top_k = 10`, the same value `p_min` reads: it is
  renormalized over those 10 candidates.
- DFlash2 reads the selector's softmax at the argmax over its `selector_top_k` (16) candidates for that predecessor,
  `1 / sum_k exp(s_k - s_max)`: renormalized over those 16.

So each factor is a top-k-conditioned estimate, and the product overstates the chain's acceptance. It is a heuristic
cut tuned by measurement, and the code comments now say so. With probabilistic DFlash2 drafting (`sample`) the cut
does not apply, since the draft is sampled and the verifier's rejection sampling reads q; the server logs that once
when the switch is on.

## Default and kill switch

Following the default-on policy: both default to 0.3, and `=0` restores the uncut draft. 0.3 is chosen from the
measurements below (on Qwen3.6 plain DFlash 0.3 is +6.5 % at `n_max 7` and +35 % at `n_max 15`, ahead of 0.5; on Qwen3.8 DFlash2 at `n_max 7` it is neutral (+0.4 %) with identical text). If you would rather keep it opt-in until your boxes have run it, the
default is one constant (`common_dflash_p_cum`, `def = 0.3f`).

Every number here is from one gfx1201 card (RX 9070). Before 0.3 is the default on gfx1100 and gfx1151 too, the gate
we would suggest is the same pair of arms there: the text with the cut off and at 0.3 (identical to no drafting on a
dense model), and the rate at `n_max 7`, where a slower verify could move the break-even.

## Packaging

- **Base**: `v20-6a72ead81-r593` (fork tip `7ff751287`); first posted on r578, then r579
- **Target fold block**: `0013` (the draft family)
- **Patches**: 0001 plain DFlash cut, 0002 DFlash2 cut, 0003 default 0.3 with kill switch, the corrected wording and
  the sampling notice; `common/speculative.cpp` only
- Stacked on #589 and #576: on `7ff751287` the three series apply in that order with strict `git apply
  --whitespace=error-all`, and the tree equals the tested branch (`2fe3139f6`). This one alone does not apply to a
  plain r593 (it needs #576's context).
- Catalogue rows: this PR adds the two rows above to `DIAGNOSTIC.md` §3 (kill-switches) and a `wip/CAMPAIGNS.md` row.

## Rebased onto r593 (2026-12-22)

Rebased onto r593 together with #589 and #576. Thank you for the r588 head-256 fix.

- The three patch bodies are the same as on r579 (`common/speculative.cpp` only, no conflict); only offsets and
  hashes moved.
- Your repo checks on the stacked r593 tree: `check-offline-tests` (CPU test build; 2 environment-exempt,
  `test-conversion-fp8` and `test-kv-cache-scales`), `check-gen-docs`, `check-tree-hygiene --diff-from 7ff751287`,
  `check-shlib-symbols` (HIP and CPU builds), `check-credit` and `validate-set`: pass.
- Text, our four prompts (and a second copy of the edit prompt for Qwen3.8), 512 tokens greedy, Linux, ROCm 10.2,
  one RX 9070 (gfx1201, 16 GB), default environment:
  - Qwen3.8-27B GSQ-RCO IQ3_S + DFlash2 `n_max 7` (`-c 8192 -ctk q4_0 -ctv q4_0`): the cut off (`=0`) and the default
    0.3 give byte-identical text to no drafting and to plain r593's DFlash2 on all five; the cut off is plain r593's
    DFlash2 in drafts and rates too. (On r589 these two arms were skipped: the card had less than our 1536 MiB floor
    free.)
  - Qwen3.6-35B-A3B Q4_K_M with `-ncmoe 22` (expert cache off) + plain DFlash `n_max 7`: both arms give exactly their
    r589 texts; as before they differ from no drafting and from each other (the host-expert batch effect under
    Verification).
- Rates from these text runs (one run each, so indicative; decode t/s, cut off -> 0.3):

  | model | drafts | python | mixed | edit | reasoning | mean |
  |---|---|---|---|---|---|---|
  | Qwen3.8 + DFlash2 | 575->543, 1190->580, 525->501, 599->530 | 115.6 -> 114.3 | 60.2 -> 65.4 | 125.1 -> 124.2 | 112.5 -> 112.3 | +0.7 % |
  | Qwen3.6 + DFlash | 673->510, 1307->462, 572->498, 725->483 | 85.5 -> 90.3 | 46.5 -> 63.9 | 99.5 -> 91.5 | 79.8 -> 85.5 | +6.4 % |

  The same picture as the r578 speed tables below (+0.4 % and +6.5 % at `n_max 7`, measured over more rounds): the cut removes most of the
  rejected rows on the mixed prompt, where long drafts fail, and costs a little where they would have held (Qwen3.6
  edit). The accepted counts barely move (Qwen3.8 428/340/435/425 -> 428/333/435/424).

### Earlier, on r579 (2026-12-21)


- The three patches apply to r579 unchanged (`common/speculative.cpp` only, no conflict). Strict `git am
  --whitespace=error` on `f1b11d019` gives exactly the tested tree.
- Your repo checks on the stacked r579 tree (with #589 and #576): `check-offline-tests` (2 environment-exempt),
  `check-tree-hygiene`, `check-shlib-symbols` (CPU and HIP builds), `check-credit`, `validate-set`, and the generated
  docs (`llama-gen-docs` rewrites them unchanged): pass.
- Text on r579, our four prompts, 512 tokens greedy. Qwen3.8-27B IQ3_S + DFlash2, `n_max 7`, `-c 8192 -ctk q4_0
  -ctv q4_0`: the cut off and the default 0.3 are byte-identical to no drafting on all four prompts, as is plain
  r579's DFlash2. Qwen3.6-35B-A3B with `-ncmoe 22` + plain DFlash `n_max 7`: as on r578, both arms differ from no
  drafting and from each other. The likely cause on r578 is the host-expert batch effect described under
  Verification; it is not re-traced on r579.
- The speed tables below were measured on r578; speed is not re-measured on r579 yet.

## Verification

Linux, ROCm 10.2, one RX 9070 (gfx1201, 16 GB), Ryzen 9 5900X. Built from the patched r578 tree. Arms interleaved
(every arm once per round, 3 rounds, a fresh server per arm and round); each cell is the median of the 3 rounds, with
the range. Greedy (`temperature 0, top_k 1, seed 1`), thinking off, 512 generated tokens, chat endpoint.

Prompts (sha256, first 12): `code-python.txt` 53da7f2387e3, `code-reasoning-mixed.txt` 97a4caa79355,
`edit-script.txt` 3d6a422c917f, `reasoning.txt` 242f5e6f2ba2 (all four attached in `prompts/`).

Models:
- Qwen3.8-27B GSQ-RCO IQ3_S (with its MTP head) and the DFlash2 head `Qwen3.8-27B-DFlash2-Q4_K_M.gguf`
  (sha256 `5ddf12671bb86e6606fc126f5943294a34bc783453af83e0dda81fca5deb73ef`). Also our own conversion, not one of
  z-lab's GGUFs: https://huggingface.co/tcclaviger/Qwen3.8-27B-DFlash2-FP8 (an FP8 block-128 copy of
  incoai/Qwen3.8-27B-DFlash2) converted with the tree's `convert_hf_to_gguf.py` to Q8_0, then `llama-quantize` Q4_K_M.
  That card names `z-lab/Qwen3.8-27B-DFlash2` as its base model, so your DFlash2 heads should be the same weights in
  another quantization; I have not compared them.
- Qwen3.6-35B-A3B UD-Q4_K_M (unsloth) and the plain DFlash head `Qwen3.6-35B-A3B-DFlash-Q4_K_M.gguf`
  (sha256 `73afd2b9fc8e3235a5c0e9f551b7e9b8f6d89302e891b1a77ca479712f941b95`). This is our own conversion, which is
  why you found no such file: z-lab publishes safetensors only. Source https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash
  revision `f181eece646affea2c38b2765f1aaa01a9734ccd`, converted with the tree's `convert_hf_to_gguf.py --outtype bf16`
  and quantized with `llama-quantize ... Q4_K_M`.

Commands: in `run53.sh` and `run54.sh` (attached); raw per-request JSON lines in `speed53.jsonl` and `speed54.jsonl`.

**Qwen3.8-27B + DFlash2, `--spec-draft-n-max 7`** (the head drafts a block of 8), `-c 16384 -ctk q8_0 -ctv q8_0`,
t/s, median of 3 interleaved rounds [range] (`run53b.sh`, `speed53.jsonl`):

| arm | mean | code | mixed | edit | reasoning | drafted / accepted |
|---|---|---|---|---|---|---|
| none | 38.5 [38.4-38.6] | 38.6 | 38.6 | 38.5 | 38.5 | |
| DFlash2, cut off (`=0`) | 118.0 [118.0-118.2] | 128.6 | 73.0 | 146.0 | 124.5 | 8094 / 4962 |
| DFlash2, default 0.3 | 118.5 [118.2-118.5] | 126.7 | 76.0 | 147.0 | 123.9 | 6387 / 4914 |
| DFlash2, 0.5 | 116.9 [116.9-117.3] | 126.7 | 71.8 | 147.2 | 122.3 | 5703 / 4848 |

Text identical in all four arms on all four prompts. On this dense model at `n_max 7` the cut is close to neutral:
+0.4 % mean (+4.1 % mixed, -1.5 % code), with 21 % fewer drafted tokens for 1 % fewer accepted; 0.5 cuts too much.
Your single r578 runs read +6 % on both your DFlash2 heads; the difference may be the heads or the box, I cannot tell
from here.

**Qwen3.6-35B-A3B UD-Q4_K_M + plain DFlash**, `-c 131072 -ctk q8_0 -ctv q8_0 -ncmoe 22 -t 12` for every arm, t/s,
median of 3 interleaved rounds [range of the round means] (`run54b.sh`, `speed54.jsonl`; machine otherwise idle):

| arm | mean | code | mixed | edit | reasoning | drafted / accepted |
|---|---|---|---|---|---|---|
| none | 60.0 [53.2-60.3] | 59.9 | 60.2 | 60.0 | 59.9 | |
| `n_max 7`, cut off (`=0`) | 88.8 [79.5-89.3] | 94.8 | 52.5 | 115.4 | 90.5 | 9831 / 4713 |
| `n_max 7`, default 0.3 | **94.6** [84.4-95.1] | 102.3 | 73.9 | 101.8 | 100.0 | 5859 / 4575 |
| `n_max 15`, cut off | 66.2 [58.9-66.8] | 78.2 | 37.6 | 74.3 | 74.6 | 19509 / 4815 |
| `n_max 15`, default 0.3 | **89.7** [89.3-90.8] | 99.9 | 69.1 | 95.7 | 95.8 | 6171 / 4671 |
| `n_max 15`, 0.5 | 87.5 [87.3-87.8] | 99.1 | 68.6 | 99.0 | 83.3 | 5169 / 4434 |

The cut is +6.5 % at `n_max 7` and +35 % at `n_max 15`: uncut, three quarters of a 15-token block is rejected and
verified for nothing. 0.5 cuts too deep. The edit prompt, where long drafts are accepted, is the one place the cut
costs (115.4 -> 101.8 at `n_max 7`). (One round ran slower for every arm alike, hence the low ends of the ranges.)

Your four-axis protocol on one GPU (gfx1201 has one card here, so not the 3-device `-sm tensor` form): Qwen3.8-27B
IQ3_S + the DFlash2 head, `--spec-draft-n-max 7`, `-c 16384 -ctk q8_0 -ctv q8_0`, your `prompts/` reasoning (thinking
on), prose, code and recall (thinking off), `-n 3000`, greedy, seed 42 (`run55.sh`, `axis55.jsonl`). One run per arm,
so the t/s column is indicative; the text column is the claim.

| axis (generated) | none t/s | DFlash2, cut off | DFlash2, default 0.3 | drafted / accepted, off -> 0.3 | text |
|---|---|---|---|---|---|
| reasoning (3000) | 38.2 | 105.3 | 106.6 | 3969 / 2432 -> 3410 / 2422 | identical in all three arms |
| prose (2172) | 36.8 | 79.1 | 82.8 | 3584 / 1659 -> 2642 / 1647 | identical |
| code (3000) | 37.5 | 131.7 | 130.9 | 3219 / 2539 -> 3052 / 2536 | identical |
| recall (498) | 37.6 | 163.0 | 163.2 | 441 / 434 -> 441 / 434 | identical |

`none == DFlash2 off == DFlash2 0.3`, byte for byte, on every axis: at `n_max 7` the verify stays inside the 8-row
purity band whichever length the cut leaves. The cut drafts 5-26 % fewer tokens for 0-1 % fewer accepted; what
that buys in speed is small on this dense 27B, and the repeated table above is the measurement of it.

Greedy text: on Qwen3.8 (no host experts) the text is byte-identical with the cut off, at 0.3, at 0.5 and with no drafting, on
all four prompts and on the four axes. On Qwen3.6 with `-ncmoe 22` every DFlash arm's text differs from no drafting,
**including the arm with the cut off**. With `=0` the patch never cuts (`p_cum > 0` guards both cuts), so that
movement is r578's plain DFlash path on this setup, not the cut. The likely cause, measured without any drafting or
rollback: with host experts, changing only the last token of a fresh batch of 8 or more rows moves the logits of its
earlier rows (deterministic, the same with `-t 1`; Qwen3.8 on the GPU stays exactly 0). A verify batch carries the
draft tokens, so they can move the accepted rows. Not traced to the op yet. The cut changes which rows are
verified, so its text differs from the uncut arm's as well.

## Your review, point by point

1. Packaging and default policy: default 0.3 with `=0` as the kill switch; catalogue rows and a CAMPAIGNS row in this
   PR; ready to fold into block `0013`, which I leave to your pipeline.
2. The probability claim: corrected in the README and in the code comments (above); the DFlash2 sampling case logs once.
3. Verification: n_max labeled on every row, interleaved repeated arms with medians and ranges, measured on r578, model
   files with hashes and provenance, prompts with hashes, commands and raw logs attached. The old single-run table and
   the r555 DFlash2 number are withdrawn.
4. `llama-batched-bench -npl 1,4,8` (Qwen3.8, `-npp 512 -ntg 128`) on r578 with the test PR, #576 and this PR applied:
   within 0.3 % of plain r578 at every `npl`. Not run here: the MTP four-axis protocol on 3 devices and
   gfx1100/gfx1151; I have one gfx1201 card. The single-GPU form of the four-axis protocol is below.

_Written with Claude Opus 5.5_
