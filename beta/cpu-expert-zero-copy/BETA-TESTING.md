# BETA-TESTING — `cpu-expert-zero-copy` (issue #434)

Hand this file to a tester.  It assumes the tester is on **native Windows HIP** (the platform the win was measured
on) or on a Linux box with a slow small-copy path; the numbers in `README.md` say why a current Linux + ROCm 10.2
box is expected to read *nothing* from the ZC arm and only a neutrality check from the scheduler bits.

Nothing here changes the delivery: apply on a scratch clone, not on a tree you care about.

## 1. Apply

```bash
git clone https://github.com/stew675/llama-cpp-rdna-boosts
git clone https://github.com/ggml-org/llama.cpp   # any clone at the release base
cd llama.cpp
git checkout 81a22ceb7                            # release.json.base (r433)
bash ../llama-cpp-rdna-boosts/scripts/apply-all.sh --include-beta .
# expected tail: "Applied tip:" + the beta commit, and a tree DIFFERENT from release.json's .tree
```

`--include-beta` applies the 20 default blocks and then `beta/*/*.patch` in filename order, one commit each.  The
applied tree **must be `a04f2d71ccb5a99a95b7085c6ef1e9dda7f15908`** for this candidate (the delivery tree plus one
commit); if it is not, stop and report — do not test a tree you cannot name.

To check the patch alone: `git apply --check <repo>/beta/cpu-expert-zero-copy/cpu-expert-zero-copy.patch`.

## 2. Build

The usual build for the platform (Windows HIP: `cmake -DGGML_HIP=ON ...`).  A build failure is a **result** —
report it with the compiler output; do not patch around it locally.

## 3. Neutrality first (both knobs OFF)

A default run must be **byte-identical** to the release tree.  This is the arm that catches a knob that is not
really off:

```bash
llama-cli -m <model> -ngl 99 -fa on -n 64 --seed 42 --temp 0 --no-display-prompt --single-turn \
  -p "The capital of France is" > off.log 2>&1
llama-cli ... (same command, on the release tree, no beta patch) > base.log 2>&1
```

The generated text must match.  (On this repo's Linux boxes the delivery's own
`scripts/extract-generated.py` gives `<N> chars sha=<12 hex>`; use whatever local diff you trust on Windows, but
compare the *generated text*, not the rate.)

## 4. The arm ladder (one arm per process, never two at once)

Run each arm from a fresh process, same model, same prompt, same `-n`, greedy, and **repeat each arm twice** — the
author's own single-knob arms move by the same ±3 % as the run-to-run spread, so a single pass cannot read them.

| arm | env | what it says |
|---|---|---|
| A | *(nothing)* | the release's behaviour on this box |
| B | `GGML_CUDA_ZC=1` | the D2H copy-kernel arm alone |
| C | `GGML_CUDA_ZC=2` | the H2D copy-kernel arm alone (expected near-inert: the delivery's async-input ring already batches through the alias) |
| D | `GGML_SCHED_FASTXFER=1` | 0-byte split inputs skipped |
| E | `GGML_SCHED_FASTXFER=2` | event fence instead of a full backend sync |
| F | `GGML_SCHED_FASTXFER=4` | a CPU split's D2H inputs batched |
| **G** | `GGML_CUDA_ZC=3 GGML_SCHED_FASTXFER=7` | **the pair — the arm that carries the claim** |
| H | `GGML_CUDA_ZC=3` | pairs with F would pin which two bits carry it; the author had not run these |

Shapes to run, in this order (the first two are the author's):

1. `--n-cpu-moe 3` (a host layer to feed), 32k context.
2. `-ncmoe 0` **with** a draft (`--spec-type draft-mtp --spec-draft-n-max 1`) — the author's residual.  Expect about
   **+4.0 %**, not the +6.5 % an earlier revision of this file quoted: that figure came from an arm his harness had
   actually launched at `-ncmoe 2` (see the note below).  At a real 0 the pair still gains, and the author has not
   traced which copies carry it.
3. The same two with `GGML_MOE_HOST_OFFLOAD=0 MOE_EXPERT_CACHE_MIB=0` if the host-expert tier would otherwise
   serve the fills (that is how the author isolated the CPU split).
4. **The PLE control** (add it if you have the time — it is the cheapest explanation of item 2): repeat the pair at
   `-ncmoe 0` with the per-layer embedding table on the device, **`-lzm off -ot
   per_layer_token_embd.weight=ROCm0`** (the `-lzm off` is load-bearing: `-ot` alone leaves the table in the model
   mapping and that arm proves nothing), and confirm it moved with `LLAMA_PLE_DEBUG=1 LLAMA_PLE_CENSUS=1` — the
   `ple gather:` lines must stop and the census must read 0 calls.  A qwen4 model reads that table from host memory
   every decode step whatever the expert placement is, so if the pair's gain collapses in this arm the residual is
   the PLE host read and the patch's own story is complete.  **Take the rate with `llama-bench`, not `llama-cli`'s
   footer** (`GREEDY-PURITY.md` §119: the footer reads up to 27 % low depending on the loader arm), and note that this
   control's answer is platform-specific — run it on your box, not by inference from ours (the Linux/gfx1201 arm that
   once suggested an answer for it is withdrawn, `wip/host-memory-unification/PROGRESS.md` 261205.008).

**Pin the placement, and print it.**  A launcher, a router preset or an auto-sizer can re-size `--n-cpu-moe` at spawn:
that is exactly how the author's first `-ncmoe 0` pass came to run at 5 and 2, which cost a whole comparison.  Echo the
**launched argv** for every arm, quote the **warm** run (his cold-vs-warm spread is ~7 t/s while two all-off passes
agreed to within 0.6), and state your `-ncmoe` next to every rate you report.

**Report, per arm:** decode t/s (two runs), the greedy text hash, and any `-lv 4` census lines the patch prints
(`zero-copy small host<->device copies on (GGML_CUDA_ZC=…, max … B)`; `device ring: batched graph-input uploads on`).
A rate without a text hash is not a result, and a knob arm without its census line is not known to have armed.

## 5. What would promote it, and what would not

* **Promote:** arm G beats arm A by a margin larger than the two-run spread, twice, on the same shape, with an
  identical text hash — and a *pair* arm names which two bits do it.  Then the delivery would take the copy-kernel
  path **behind the same `ROCM_Host` shape** for small copies, default-on only on the platform that measures it, with
  a kill switch, and the D2H half folded into `wip/host-memory-unification/`'s U7 rather than as a separate knob.
* **Refute:** G reads within the spread of A, or the text moves.  Either way the candidate moves to
  `archive/work/cpu-expert-zero-copy/` with the numbers, and the campaign keeps the D2H *shape* question, which is
  platform-neutral.

## 6. Do not

* Do not turn the knobs on for the Linux validation arms and quote a rate from them: the copy kernel is ~4x the cost
  of the copy engine there (`WORKLOG.md` 261205.003), so a Linux "win" would be an artefact of the shape that
  platform does not have.
* Do not report a rate from one run, or from a run whose text hash you did not compare against arm A.
