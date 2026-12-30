# 2026-12-29 -- PR #687: short prompts first when several prompts wait on a recurrent / hybrid model (r694)

Contributor PR #687 (`@briansp2020`, `register`) adds `share_prompt_ubatches()` to
`tools/server/server-context.cpp`: on a recurrent / hybrid model when a step has fewer whole prompt ubatches than
prompts waiting (two prompts are enough at `-b == -ub`), whole ubatches go to the prompt with the fewest tokens
left, with a prompt that got nothing for 4 steps promoted ahead.  The guard keeps the fair share for room-for-every
/ no-whole-ubatch / paused-request steps and for non-recurrent models; `LLAMA_SERVER_PREFILL_SHORT_FIRST=0` is the
kill switch.  Folded into block `0019` by last-touch ownership (feature layer `0016`); no block added/renumbered.

## Contributor measurements (their box: 2x R9700 `-sm tensor`, ROCm 10.2, NemoChonk-Nano-95B-A7B UD-Q4_K_XL + MTP
head, q8_0 KV, `-c 262144 -np 4 -kvu -ub 2048`)

| scenario | stock `-b 2048` | patch `-b 2048` | stock `-b 4096` | patch `-b 4096` |
|---|---:|---:|---:|---:|
| 1.6K follow-up on slot 3, 3 s into a 100K cold prompt on slot 0 | 19.2 s | 0.9 s | 2.0 s | 2.0 s |
| new 10K prompt on slot 3, 3 s into a 100K cold prompt on slot 0 | 19.3 s | 2.4 s | 4.7 s | 4.7 s |
| two 100K cold prompts, 1 s apart (slot 0 / slot 1) | 20.4 / 39.7 s | 24.8 / 40.2 s | 40.2 / 39.9 s | 40.2 / 40.0 s |
| 60K on slot 0, stream of 5K prompts on other slots | 13.3 s | 50.5 s | 28.6 s | 44.1 s |
| 60K on slot 3, same stream | 154.2 s (stream stopped at 150 s) | 50.4 s | 60.3 s | 42.8 s |

The author corrected the first upload in follow-up commit `4becefb8`: its patch body said a 16-step limit while the
README and logs measured the 4-step limit (the separate 16-step arm read 60K = 146 s).  The updated patch is the
4-step one and produces r693 tree `dafba2b961cec8310e3bda389ce7cb266bf74554` exactly.

## Delivery measurement (gfx1201, ROCm 10.2, Qwen3.5-4B Q8_0 hybrid/recurrent, 1 GPU, `-np 2 -c 65536 -b 2048 -ub
2048 -kvu -ctk/ctv q8_0`, greedy seed 42)

`scripts/gate-prefill-short-first.sh` (new gate 94, two arms on one binary, 16K cold prompt on slot 0, 600-token
prompt on slot 1 after 250 ms):

| arm | short TTFT | short text | long first-tokens | stream long (1.5K prompts on slot 1) |
|---|---:|---|---|---:|
| `LLAMA_SERVER_PREFILL_SHORT_FIRST=0` (base) | 1.725 s | `2f3f7e44660a` | `e5a82702ea26` | 2.13 s (1 reply) |
| default | **0.529 s (3.26x)** | `2f3f7e44660a` | `e5a82702ea26` | 3.12 s (6 replies), same text |

Short text is byte-identical solo vs overlapped and across arms; long text is identical across arms and under the
stream; the 16K prompt finishes 1.61x its solo time under the continuous stream (no starvation).  The kill switch
reproduces pre-r694 TTFT and text (`1.732 s` / `2f3f7e44660a`).  `--self-test` rejects the pre-r694 policy.

## Release gates on tree `00593a14e7c250b55e5d43f3732f18f10d619186` (derived tip `c1bc3f069`)

`validate-set.sh` PASS (strict 21/21, tree match, closure 17/32, syntax 73/76, rung 0 unexplained / 0 moved / 1
new env, hub churn 0, credit 67 handles / 267 rows / 0 debt, numeric 89 rows); `check-credit.sh --strict` PASS;
`check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt);
`gate-optional-build.sh` SKIP (0 optional); whole-set `all` build rc 0 at the final tree; canonical
`gate-prefill-logits.sh` **0.000000 / 100.000 %**; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU
and 3-GPU tensor); MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`,
draft-mtp n3 vs none) `none == draft-mtp` all axes (R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666
cc067c8ccfd9`, K `2167 5ebd156073f6`; acceptance 0.75801 / 0.71993 / 0.87874 / 0.99462); `llama-batched-bench
-npp 16 -ntg 32 -npl 1,4,8` (Qwen3.8-27B Q8_0, 3-GPU `-sm tensor`, q8_0 KV) rc 0; `gate-prefill-short-first.sh`
PASS + `--self-test` PASS; `gate-prefill-fairness.sh` dense 4B PASS (1.724 -> 0.654 s 2.6x, share 15/15, lone
-2.1 %, text identical) + `--self-test` PASS; streamed host-expert (Flash-Next GSQ-IQ3_XXS 2-GPU `-sm tensor
-ncmoe 47`, `MOE_EXPERT_CACHE_MIB=8192`) PASS (15.66 -> 6.35 s 2.5x, share 15/15, lone +0.4 %, text identical);
pooled KV PASS (1.70 -> 0.41 s 4.1x, share 15/15, lone -0.1 %); **MTP-n3 fairness arm**: the gate's
time-separated lone-prefill check failed on the shipped build (27B IQ3_S 1340 -> 1222 t/s three runs, Q4_K_XL
1283 -> 1180, 35B 4973 -> 4185) while the stock r693 control on IQ3_S read PASS (1232 -> 1227, -0.4 %); a direct
alternating lone-prefill control on the shipped build read base/cand 1193/1293, 1291/1290, 1290/1287 t/s (steady
equal) and the single-prompt path is inert in this change -- recorded as GPU/DPM drift on time-separated lone
servers, not a code regression (gate not edited); `gate-prefill-duty.sh` dense 4B PASS (14 -> 126 tokens 9.0x,
stretch 2.19x, lone -0.3 %, text identical), 27B IQ3_S + draft-mtp n3 PASS (51 -> 395 tokens 7.7x, stretch 1.72x,
acceptance 0.90307 both arms, lone -0.1 %), 35B-A3B `-ncmoe 20` PASS (14 -> 169 tokens 12.1x, stretch 1.96x, lone
+0.9 %); `gate-prefill-progress.sh` PASS (5/5 progressed, prompt done 1.55 s vs decoder 8.42 s); `gate-kv-admit.sh`
PASS; `gate-park-idle-slots.sh` PASS; `gate-cache-ram.sh --quick` PASS; `gate-server-text-reuse.sh` PASS 20/20;
`gate-ckpt-reuse.sh` PASS; GPU journals clean since 16:30 (full journal flags the pre-existing 10:39 r691 fault);
cross-arch builds (`fingon` gfx1100, `halo` gfx1151) not run this session (hosts unavailable), host-side C++ only.

Records: `INVARIANTS.md` r694; `DIAGNOSTIC.md`/`ENVIRONMENT.md` §80; `GREEDY-PURITY.md` §146;
`patches/README.md` 261229.025; `archive/work/pr-687-prompt-order-r692/RESOLUTION.md`; `WORKLOG.md` 261229.025.
