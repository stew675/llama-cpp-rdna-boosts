# The MTP draft's host h-rows ingest is not reproducible under host-expert offload (2026-12-10, r473, block `0013`)

This is the measurement behind `INVARIANTS.md` r471 item 4's correction and the r473 default flip: the
`draft-mtp` non-reproducibility first reported against a small expert arena is **not the expert cache** — it
is the MTP draft's catch-up ingest state, and the **host** h-rows path is the carrier.

## The arm

One build, fresh process per run, greedy, no `-lv` on a text arm:

```
MODEL  /llm/models/Qwen3.6/35B-A3B/Q8_0/Qwen3.6-35B-A3B-Q8_0.gguf     (in-model MTP, no -md)
FLAGS  -ngl 99 -sm layer -c 32768 -b 2048 -ub 2048 -ctk f16 -ctv f16 -fa auto
       -ncmoe 24 --limit-host-experts 8 -t 8
       --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0
       -p prompts/prose-rdna-boosts.txt -n 300 --seed 42 --temp 0 --single-turn --no-display-prompt
ENV    HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0
       OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
VARY   MOE_EXPERT_CACHE_MIB (per device) / -ncmoe / --spec-type / LLAMA_MTP_DEV_ROWS
HASH   scripts/extract-generated.py LOG
```

box: 3 x R9700 (gfx1201), ROCm 10.2, 32 cores, 91 GiB RAM.  r472 tree `7d0da543` for the pre-fix arms;
the r473 tree `857a9298` for the fix.  Both from one source path (`~/llama-scratch`, ccache).

## What was ruled out (the partitions that moved the conclusion)

Pre-fix r472 build, `-n 300`, fresh processes:

| arm | result |
|---|---|
| `MOE_EXPERT_CACHE_MIB=8192`, `draft-mtp` | **spread**: 8 distinct texts in 8 runs (also 8 distinct in 10 on a later batch) |
| `MOE_EXPERT_CACHE_MIB=12288`, `draft-mtp` | one text, 14/14 (`92021e56ee6e`) |
| `MOE_EXPERT_CACHE_MIB=8192`, `--spec-type none` | one text, 8/8 (`92021e56ee6e`) |
| `MOE_EXPERT_CACHE_MIB=8192`, `--spec-type ngram-simple` (verify width > 1) | one text, 8/8 |
| `MOE_EXPERT_CACHE_MIB=0` (cache entirely off), `-ncmoe 24` | **spread**: 9 distinct in 10 |
| `MOE_EXPERT_CACHE_MIB=0`, `-ncmoe 48` | **spread**: 8/8 |
| `-ncmoe 8` (few host layers), 8192 | one text, 8/8 |
| `-lme mirror` (whole host expert set pinned), 8192 | **spread**: 7 distinct in 8 |

So the arena size is a timing/threshold knob, not the carrier, and neither the pool nor the pageable master is
required.  The `MOE_HOST_POOL_COLD`, `MOE_EXPERT_CACHE_ADMIT`, `MOE_EXPERT_SEED`, the cache validate/verify
arms, `GGML_MOE_DEVREMAP=0`, `GGML_CUDA_DISABLE_GRAPHS=1` and the device-remap/`takeover` censuses were all
ruled out the same way (each still spread, or spread identically).  A stream-ordered byte-compare of the
arena slots found **no** wrong bytes at the moment of use: the content is right, the ingest state is not.

## The cause and the fix

`common/speculative.cpp`'s MTP driver has two ingest paths.  The default (r293–r472) copied the target's
`h_nextn` rows back to the host and fed them to the draft with `batch.set_embd_state(...)`; the device path
(`LLAMA_MTP_DEV_ROWS=1`, upstream #31927) keeps the rows in the target's event-guarded device buffer and lets
the drafter read the row indices.

* The **device** path reads ONE text: **16/16** at 8192 (`92021e56ee6e`), and **8/8** at
  `MOE_EXPERT_CACHE_MIB=0 -ncmoe 48`.
* The **host** path spreads: 8/8.  Reading the target rows from the device but still feeding host rows did
  **not** fix it, so the defect is the host feed, not the target readback.

The fix is the one-line default flip in `mtp_dev_rows_enabled()`: the device ingest is the default, and
`LLAMA_MTP_DEV_ROWS=0` restores the host path (the bisect arm).  The cost is the ordering handshake (one
blocking event wait and two blocking row copies per decode round); it was neutral on this box and a measured
−1.3…−1.6 % decode loss on a Windows/HIP box when it was the opt-in (issue #318), which correctness now
outranks.

Post-fix r473 tree (same arm, fresh processes):

| arm | result |
|---|---|
| default (device ingest), 8192 | **one text, 16/16** (`1182 chars sha=92021e56ee6e`) |
| default, `MOE_EXPERT_CACHE_MIB=0 -ncmoe 48` | **one text, 8/8** |
| `LLAMA_MTP_DEV_ROWS=0`, 8192 | **spread, 8/8** (the defect is still reachable) |
| `-n 3000`, `--spec-type none` vs default (`draft-mtp`) | one text, `8d60e638538f` both; draft acceptance 771/1161 (0.66408) |
| `-n 3000`, `LLAMA_MTP_DEV_ROWS=0` | `ed9c3e30e85e` -- the host ingest still changes the text at depth |

## The oracle

`scripts/gate-moe-residency-repro.sh` (gate 65): N=8 fresh processes at 8192 with `draft-mtp` must read ONE
text; the 12288 pressure control and the `--spec-type none` trigger control must read that same text; the
`-lv 4` census must show `evictions > 0` and a `draft acceptance` line; `check-gpu-faults.sh`.  It FAILs on
the pre-fix tree and on the r473 tree with `LLAMA_MTP_DEV_ROWS=0` (4 distinct in a `--quick` run), and PASSes
on the r473 default (4/4 in `--quick`, 16/16 at the full N).

Record: `WORKLOG.md` 261210.014, `INVARIANTS.md` r471 item 4, `patches/README.md` block `0013`,
`ENVIRONMENT.md`/`DIAGNOSTIC.md` §3, `MANIFESTS.md` gate 65.
