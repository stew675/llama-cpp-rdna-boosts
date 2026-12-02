# Issues #401 / #403 — the RDNA3_0 text moves, the escapes, and what a task pass/fail can and cannot tell you

*Closed at **r405** (2026-12-02).  Reporter: [@tazmaniax](https://github.com/tazmaniax) (Chris Webb), Radeon 780M
(gfx1103 with `HSA_OVERRIDE_GFX_VERSION=11.0.0`), ROCm 10.2 in Docker.  Both issues report the same class of event:
a default-on kernel choice moves that arch's greedy text, a task then fails, and reverting that one change restores
it.  Both changes are measured wins here and neither is a defect, so the release keeps them as the default and ships
a **documented build-time escape** for each.*

Reproduced on: RX 7900 XTX (gfx1100, RDNA3_0), ROCm 10.2.0 (`/opt/rocm-10.2.0-gfx1100`), one GPU,
`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS` + `mtp-Qwen3.8-Flash-Next-shared-Q8_0`, the reporter's own attached requests.

Server shape (the reporter's, adapted to one discrete card):
`-c 16384 -np 1 -b 128 -ub 128 -fa on -ctk q8_0 -ctv q8_0 --n-cpu-moe 48
--override-tensor 'per_layer_token_embd.*=CPU' --load-mode none --lazy-mode auto -lme 44 --cache-ram 6144
--spec-type draft-mtp --spec-draft-n-max 2`, env `MOE_EXPERT_HEATMAP=load` (`GREEDY-PURITY.md` §89) and
`ROCBLAS_USE_HIPBLASLT=0` (§44).  Two runs per arm are deterministic.

## The reproduction

| probe | r405 default | with the escape |
|---|---|---|
| #401 SQL (`sql-job-report-r1`, `max_tokens=96`, logprobs) | tokens 1-36 identical, token 37 ` Need` **-1.0089** over ` For` -1.0850 | token 37 ` For` **-0.8960** over ` Need` -1.1161 |
| #403 compose (`compose-hardening-r1`, unmodified) | **passes**, sha `e0a7aaa763cb5da8`, 2374 tokens, top-level `volumes: {dbdata:{}}` | FA escape: **fails**, sha `9c837d53d706065f`, 2365 tokens, no top-level `volumes` |
| #403 compose, Q5_K escape only | — | fails, sha `3d4827fc894ce486`, 2365 tokens, no top-level `volumes` |

Two facts matter more than the verdicts.

1. **The default build's compose answer is byte-identical to the reporter's own PASSING arm** (their
   `mmvq-revert` variant, sha `e0a7aaa7…`, 2374 tokens), and the FA-escape answer is byte-identical to their
   FAILING baseline (`9c837d53…`, 2365 tokens).  So at r405 the near-tie is decided by the **attention row**, where
   at r368 it was decided by the **Q5_K dot product** — the same report, the opposite attribution, because
   everything else in the build moved in between.
2. **Therefore a task pass/fail ranks a build, it does not localise a change.**  A report of the form "reverting X
   restores my answer" is evidence that X moves the text; it is not evidence that X is wrong.  The honest
   deliverable is the escape plus the instruction to pin the arithmetic you validated on.

## Why the changes stay the default (measured at r405, this card)

Dense Q5_K `mmvq`, `test-backend-ops perf -o MUL_MAT -p type_a=q5_K`, `m 4096 k 14336` µs/call:

| n | VDR 4 (default) | VDR 2 (escape) | delta |
|---|---|---|---|
| 1 | 22.18 | 32.52 | -31.8 % |
| 2 | 26.98 | 41.98 | -35.7 % |
| 3 | 33.97 | 51.75 | -34.4 % |
| 4 | 41.42 | 61.40 | -32.5 % |
| 5 | 50.72 | 74.91 | -32.3 % |
| 8 | 70.02 | 99.22 | -29.4 % |

RDNA3_0 head-256 attention row (`ggml-org/llama.cpp#31746`) vs the generic row, 27B UD-Q4_K_M, q8_0 KV,
`llama-bench -p 4096 -n 16 -ub 1024 -b 2048 -r 3`:

| depth | row ON (default) | row OFF (escape) | delta |
|---|---|---|---|
| 0 | 1291.94 ± 1.94 | 1282.62 ± 1.33 | +0.7 % |
| 32768 | 946.14 ± 2.08 | 921.51 ± 1.36 | +2.7 % |
| 81920 | 678.43 ± 0.75 | 646.95 ± 0.39 | +4.9 % |
| tg16 (0 / 32k / 80k) | 43.60 / 40.84 / 36.51 | 43.65 / 40.81 / 36.48 | flat |

Op oracles, both arms: `test-backend-ops test -o MUL_MAT -p type_a=q5_K` **OK**, and
`test-backend-ops test -o FLASH_ATTN_EXT -p hsk=256` **OK**.

## What the reporter established, kept for the next reader

* Both Q5_K forms are **exact against a scalar decoder**: **811 008** scaled-integer checks over 512 signed basis
  cases and 16 384 pseudorandom blocks, on the reporter's 780M with the `gfx1100` target.
* The difference is **fp rounding only**, and the newer form is the *nearer* one: one block read
  `-22.480655670166016` (VDR 2), `-22.480649948120117` (VDR 4), against a double-precision reference of
  `-22.480650632176548`, with contraction both off and on.
* The r372 attention row's own record measured the text move on **one prompt** and reported the q8_0 arm
  "unchanged"; that was an observation about that prompt, not about q8_0 (the reporter's q8_0 Flash-Next arm
  moves).  A single-prompt "unchanged" is not evidence of arch neutrality.

## Files

* `scripts/gate-rdna3-text-escapes.sh` — the gate that keeps both escapes honest (see `MANIFESTS.md`).
* `GREEDY-PURITY.md` §111 (the Q5_K correction) and §114 (a config row is arithmetic).
* `ENVIRONMENT.md` §14 (both options), `DIAGNOSTIC.md` §14 (why a build-time escape, and what its evidence is).
* `INVARIANTS.md` r405, `WORKLOG.md` 261202.005, `patches/README.md` blocks 0000/0001/0003/0004.
