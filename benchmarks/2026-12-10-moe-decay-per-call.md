# The MoE expert cache's LFRU decay clock, measured (2026-12-10, r471, contributor PR #443)

The promoted change is a **unit** change, not a kernel: the decay now advances by one token's routed ids once per
decode **policy call** instead of once per routed id, so `MOE_EXPERT_CACHE_PERIOD` means the same thing at every call
width.  This record is the A/B behind the decision (`INVARIANTS.md` r471) and the reason the submission's own headline
number is not repeated here.

## What was measured, on what

* box: 3 x R9700 (gfx1201), ROCm 10.2, delivery build (`~/bin/build-llama-rocm` profile), r470 tree
  `55ccee2a5d88` vs the r471 tree `2352624492c1` (r470 + the promoted hunks; the *same* tree the release ships).
* Both builds from one source path (ccache), one process at a time, nothing else running.
* `ROCBLAS_USE_HIPBLASLT=0` on every fresh-process arm (`INVARIANTS.md` §44), `MOE_EXPERT_HEATMAP=load`
  (`GREEDY-PURITY.md` §89), greedy (`--temp 0 --seed 42`), text hashed with `scripts/extract-generated.py` (no `-lv`
  on a text arm), `-lv 4` only on the census/acceptance arms.

### Arm A -- the delivery's host-expert shape (the PR's own shape)

Flash-Next `GSQ-RCO-IQ3_S` + `mtp-...-shared-Q8_0`, 2 devices `-sm tensor`, `--n-cpu-moe 47 -lme 47 --load-mode dio
--lazy-mode auto -ub 6144 -b 6144 --cache-ram 1024`, `MOE_HOST_POOL_RAM_PCT=0 LLAMA_KV_REGION_POOL=0
GGML_CUDA_SLAB_HEADROOM_MIB=1536 GGML_CUDA_ALLREDUCE=ce`, `MOE_EXPERT_CACHE_MIB=12288`/device (the PR's 24 GiB
arena), `prompts/prose-rdna-boosts.txt`.

| arm | stock (r470) | patch (r471) | verdict |
|---|---|---|---|
| MTP-3, 512-token decode, 6 runs each | 78.37 t/s (77.2-79.7) | 77.82 t/s (76.9-79.2) | −0.7 %, inside the run band |
| T = 1, 512-token decode, 3 runs each | 51.63 (51.6-51.7) | 51.30 (51.2-51.4) | −0.6 % |
| MTP-3, **server** `/completion` 512 tokens, steady state (3 requests each) | 111.56 t/s | 111.75 t/s | +0.2 % |
| greedy text (300 tokens, no `-lv`) | 1349 chars `sha=e306eb962e73` | identical, 2/2 each | text-neutral |
| draft acceptance | 0.54202 / 0.49433 | identical to 5 dp | text-neutral |
| arena hit census | 96.84 % | 96.94 % | the clock is live |

The PR's own table reported +3.5 % on a server 512-token decode (its only cell above its own 95-124 t/s per-64-token
noise); the same cell on this box, in this harness, reads +0.2 %.  Its other cells (+0.8 % greedy, +1.5 % a 4.4K
decode) are inside the band the deltas are quoted from.

### Arm B -- the protocol's MoE arm, and the multi-slot case the PR did not run

Qwen3.6-35B-A3B Q8_0 (in-model MTP head), 1 device, `-sm layer -ncmoe 24 --limit-host-experts 8`, auto arena
(11.5-12.8 GiB, 59 % of the cache-managed expert set -- a partial arena), `prompts/prose-rdna-boosts.txt`.

| arm | stock | patch |
|---|---|---|
| MTP-3, `-n 3000` (2 runs each) | 105.5 / 105.7 | 105.5 / 105.0 |
| T = 1, `-n 2000` (2 runs each) | 61.0 / 61.1 | 61.1 / 61.8 |
| greedy text, T = 1 and MTP-3 | 1182 chars `sha=92021e56ee6e` | identical |
| hit census, T = 1 | 98.74 % | 98.74 % (by construction: the same schedule) |
| hit census, MTP-3 | 98.00 % | 98.21 % |
| `llama-batched-bench -npp 512 -ntg 128 -npl 1,4,8`, 2 reps: tg per stream | 40.24/39.02, 155.01/153.41, 250.58/254.58 | 39.04/38.88, 153.11/153.67, 253.18/252.71 |

`-npl 1,4,8` is the arm a MoE host-expert path change owes (`MANIFESTS.md` gate 2) and the one the submission
omitted: a batched decode call carries `n_parallel` tokens, so the per-call clock stretches the window by the batch
width exactly as it does at an MTP verify width.  It is neutral with no direction.

## Why the small-arena row of the submission is not an oracle

At `MOE_EXPERT_CACHE_MIB=8192` (8 GiB/device, ~35 % of the expert set) the arm is **not reproducible even within one
build**: three stock runs on the same config read `5e60f2032aa8`, `ea7eda70796a` and `333e1cb28336` (1211 / 722 / 913
chars).  A pressure sweep on the **stock r470** build, MTP, no `-lv`, two runs each, pins the class: `8192` reads
`e8a81d5f6f52` / `9e4d95dad60c`; `12288` and the auto arena (both ~59 %) read `92021e56ee6e` twice; and **plain decode
(`--spec-type none`) is stable even at 8192** (3/3 `92021e56ee6e`).  So it is a *speculator* effect at high fill
pressure, pre-existing and independent of this change (`INVARIANTS.md` r471 item 4 — corrected in r473: the cause is the MTP host h-rows ingest, see
`benchmarks/2026-12-10-mtp-host-rows-repro.md`) — the delivery's
independence test was: the eager policy arm (`GGML_MOE_DEVREMAP=0`) made the same residency decisions to the digit and
still diverged, so the policy is not the carrier.  A residency policy at that pressure makes the greedy text state-dependent (the device-remap policy runs one
call late and skips a call whose routing is not back yet), so the PR's 8 GiB hit-rate dip (77.3 -> 76.9 %) can neither
support nor refute the change, and no throughput delta from that class should be quoted.  The 12 GiB and the auto arena
*both* reproduce (2/2 and 2/2), which is why the decision rests on them.

## Verdict

The change buys **policy invariance** (the knob now means one thing at T = 1, at an MTP verify width and at a batched
decode width) and, on the delivery's own arms, no throughput.  It ships on that basis, default-on, with
`MOE_EXPERT_CACHE_DECAY_PER_CALL=0` as the exact restore of the pre-r471 clock — and with the claim written as
measured arms, never as "the output does not change".
