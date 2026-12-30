# PR #687 resolution -- short prompts first when several prompts wait on a recurrent / hybrid model (r694, 2026-12-29)

**Outcome:** accepted and integrated into existing block `0019` by last-touch file ownership (the feature is the
server prompt-admission layer `0016`; `tools/server/server-context.cpp`'s last old block is `0019`, the r693
bimodal/context layer, so the preserving fold lands the hunk there).  No block added, renumbered or retired; no
CLI option or `#define` added; one new environment variable (`LLAMA_SERVER_PREFILL_SHORT_FIRST`, default on, `=0`
kill switch) catalogued in `DIAGNOSTIC.md` / `ENVIRONMENT.md` §80.  The PR's submission directory is carried here
whole (no stub).  The change is host-side scheduling only: no kernel, no arithmetic expression or data-layout
change.

## What the PR proposed

One patch (+55 lines, `tools/server/server-context.cpp`) adding `share_prompt_ubatches()` for a recurrent /
hybrid model when a step has fewer whole prompt ubatches than prompts waiting (two prompts are enough at
`-b == -ub`).  The whole ubatches go to the prompt with the fewest tokens left (SRPT), and a prompt that got
nothing for 4 steps in a row is promoted ahead so a long prompt under a short-prompt stream still progresses.
Steps with room for every prompt, steps with less than one whole ubatch free, and steps with a paused/preempted
request keep the existing max-min fair share; non-recurrent models are untouched.
`LLAMA_SERVER_PREFILL_SHORT_FIRST=0` restores the old policy.

The contributor measured on 2x R9700 `-sm tensor`, ROCm 10.2, NemoChonk-Nano-95B-A7B UD-Q4_K_XL + MTP head,
q8_0 KV, `-c 262144 -np 4 -kvu -ub 2048`: a 1.6K follow-up on slot 3 behind a 100K cold prompt on slot 0 read
19.2 -> 0.9 s at `-b 2048`, and a new 10K prompt 19.3 -> 2.4 s; `-b 4096` (two whole ubatches) was flat as
expected.  A 100K greedy prompt alone read the same text on stock and patched; paused requests completed 32/32
on both builds; no faults, aborts or empty batches.  The author disclosed the trade at `-b 2048`: a 60K prompt
under a constant 5K stream reads 13.3 -> 50.5 s (it loses its accidental slot-order priority), and a limit of 16
steps was rejected because 60K then took 146 s.

## Independent assessment

**Sound and reproduces on gfx1201.**  The updated PR patch applies cleanly to r693 and produces the recorded tree
`dafba2b961cec8310e3bda389ce7cb266bf74554` exactly.  On Qwen3.5-4B Q8_0 (hybrid/recurrent, 1 GPU, `-np 2 -c 65536
-b 2048 -ub 2048 -kvu -ctk/ctv q8_0`), a 600-token prompt on slot 1 arriving 250 ms into a 16K cold prompt on
slot 0 reads short TTFT **1.725 s -> 0.529 s (3.26x)** on stock vs default; the kill switch reproduces stock
(`1.732 s`, same text); the short request's greedy text is byte-identical solo vs overlapped (`2f3f7e44660a`) and
across arms, and the long request's first tokens agree (`e5a82702ea26`); under a continuous 1.5K-prompt stream on
the other slot the 16K prompt still finishes at 3.12 s vs 1.94 s solo (ratio 1.61x) with the same text
(`e5a82702ea26`) -- the 4-step promotion prevents starvation.  The PR's NemoChonk table was not re-run here; the
mechanism and text-purity claim reproduce on the 4B hybrid arm and the supplied logs/order.py/pause.py are in
this archive.

**Findings / adaptations:**

1. **16 vs 4 step-limit discrepancy (reported before integration).**  The first upload's patch body and commit
   message said 16 steps while its README and measurements said 4 (the log labelled "attached, limit 4" read
   60K = 50.5 s, while the separate limit-16 arm read 146 s); the author pushed follow-up commit `4becefb8`
   correcting the patch to the measured 4-step limit and updating the tree hashes.  Integration uses 4.
2. **Stale per-slot wait counter.**  `prefill_skipped` was reset only when the branch was inactive; a request
   cancelled/replaced while a slot was starved could leave a new request on that slot with inherited priority.
   The integration resets inactive slots' counters when the branch runs and uses a named `k_wait_limit = 4`.
3. **Census.**  The startup `prefill admission:` line now ends `..., duty = N, short_first = on|off, no-decode =
   n_batch`, so a log states the policy that ran (the existing fairness/duty regexes still match); the new gate
   asserts it per arm.
4. **Gate coverage.**  The existing fairness/duty/progress gates cannot see this branch: they use `-ub 512` with
   `-b 2048` or a decoding slot, where the guard returns false.  Added `scripts/gate-prefill-short-first.sh`
   (gate **94**) with arms `LLAMA_SERVER_PREFILL_SHORT_FIRST=0` vs default, the TTFT/text/starvation checks above,
   census checks, GPU-fault scan, and `--self-test` (kill switch as both arms must fail the short-TTFT check).
5. **Placement.**  `tools/server/server-context.cpp` was last touched by old block `0019` (r693 bimodal context
   lines), so `scripts/fold-into-blocks.py`'s preserving last-touch fold places the hunk in block `0019` (same
   placement rule as r693).  The applied tree and all earlier rungs are preserved; no block added/renumbered.

## Integration

PR #687 (updated head `4becefb8`) carries the corrected patch; the submission directory is preserved here whole.
The change was folded with `scripts/fold-into-blocks.py` onto the r693 chain (`base` `96585a55b`, old tip
`2596623e1`, new tree `00593a14e7c250b55e5d43f3732f18f10d619186`): `tools/server/server-context.cpp` -> block
`0019` by last-touch ownership; every untouched rung preserved; final tree matches the new tip exactly.  Patches
regenerated (`0019`..`0300` + net); `release.json` derived `v20-96585a55b-r694` (base `96585a55b`, tree
`00593a14e7c250b55e5d43f3732f18f10d619186`, tip `c1bc3f069`, 20 official + `0300` = 21 default blocks, 0
optional).

## Validation

**Tree `00593a14e7c250b55e5d43f3732f18f10d619186` (derived tip `c1bc3f069`, release `v20-96585a55b-r694`).**
`scripts/gate-prefill-short-first.sh` **PASS** (short TTFT 1.73 -> 0.53 s = 3.26x, solo/overlap/cross-arm text
`2f3f7e44660a` and `e5a82702ea26`, stream non-starvation 3.12 vs 1.94 s, census `short_first = off/on`, GPU faults
clean); `--self-test` **PASS** (rejects the pre-r694 policy); `gate-prefill-fairness.sh` dense 4B **PASS**
(1.724 -> 0.654 s 2.6x, share split 15/15, lone -2.1 %, text identical, journal clean), `--self-test` **PASS**;
fairness streamed host-expert (Flash-Next GSQ-IQ3_XXS 2-GPU `-sm tensor -ncmoe 47`, `MOE_EXPERT_CACHE_MIB=8192`)
**PASS** (15.66 -> 6.35 s 2.5x, share 15/15, lone +0.4 %, text identical), pooled KV **PASS** (1.70 -> 0.41 s
4.1x, share 15/15, lone -0.1 %).  **MTP-n3 fairness arm flake (recorded, not fixed):** the gate's
time-separated lone-prefill check read 1340 -> 1222 t/s on 27B IQ3_S (and similar on 27B Q4_K_XL / 35B-A3B Q4),
while the stock r693 control on the same 27B IQ3_S shape read PASS (1232 -> 1227, -0.4 %); a direct alternating
lone-prefill control on the shipped build read base/cand 1193/1293, 1291/1290, 1290/1287 t/s (steady equal), and
the single-prompt path is inert in this change (baseline FAIR=0 never calls `share_prompt_ubatches`).  Recorded
as GPU/DPM drift on this box's time-separated lone servers, not a regression.  `gate-prefill-duty.sh` dense 4B
**PASS** (14 -> 126 tokens 9.0x, stretch 2.19x, lone -0.3 %, text identical), 27B IQ3_S + draft-mtp n3 **PASS**
(51 -> 395 tokens 7.7x, stretch 1.72x, acceptance 0.90307 both arms, lone -0.1 %), 35B-A3B `-ncmoe 20` **PASS**
(14 -> 169 tokens 12.1x, stretch 1.96x, lone +0.9 %); `gate-prefill-progress.sh` **PASS** (5/5 contended steps
progressed, prompt done 1.55 s vs decoder 8.42 s, journal clean); `gate-kv-admit.sh` **PASS**,
`gate-park-idle-slots.sh` **PASS**, `gate-cache-ram.sh --quick` **PASS**, `gate-server-text-reuse.sh` **PASS
20/20**, `gate-ckpt-reuse.sh` **PASS**.  Coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and
3-GPU tensor); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; MTP four-axis Protocol A
(Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp n3 vs none) `none == draft-mtp`
all axes (R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`;
acceptance 0.75801 / 0.71993 / 0.87874 / 0.99462); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8`
(Qwen3.8-27B Q8_0, 3-GPU `-sm tensor`, q8_0 KV) rc 0.  `scripts/validate-set.sh` **PASS** (strict 21/21
fresh-tarball apply, tree match, whitespace OK, closure 17 within 32, syntax 73 within 76, rung 0 unexplained / 0
moved / 1 new env, hub churn 0, credit 67 handles / 267 rows / 0 debt, numeric 89 rows); `check-credit.sh
--strict` PASS; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4
environment-exempt); `check-gpu-faults.sh --since "2026-12-29 16:30:00"` clean (full-journal flags the
pre-existing 10:39 r691 fault); `gate-optional-build.sh` SKIP (0 optional); whole-set `all` build rc 0 at the
final tree.  Cross-arch builds on `fingon`/`halo` were not run (hosts unavailable); host-side C++ only.  Release
commit/tag/push and container publish await maintainer confirmation.

## Records

`patches/README.md` 261229.025; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §80; `GREEDY-PURITY.md` §146; `INVARIANTS.md`
r694; `CONTRIBUTORS.md` PR #687; `MANIFESTS.md` block 0016/0019 rows; `benchmarks/2026-12-29-pr687-prompt-order.md`;
`WORKLOG.md` 261229.025; `archive/work/pr-687-prompt-order-r692/` with this `RESOLUTION.md`.
