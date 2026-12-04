# HANDOVER → the 3-GPU box (final testing, the pool decision, wrap-up)

> **SUPERSEDED FOR THE PROMOTION (2026-12-04):** this brief's remaining instructions were executed and the
> campaign is now at the promotion stage.  **Read [`HANDOVER-PROMOTION.md`](HANDOVER-PROMOTION.md)** for the
> current state, the four decisions the maintainer owes, and the r420 cut; and
> [`gpu-multi/README.md`](gpu-multi/README.md) for the multi-GPU record and the selection rule.  This file stays
> as the record of the 3-GPU brief.

> **STATUS 2026-12-03 — READ THIS BLOCK FIRST, IT SUPERSEDES §1's FIRST BULLET AND ALL OF §2's PREAMBLE.**
>
> **§2's central worry is CLOSED: the 24.7 reproduces, and the 16.6 was a load-mode defect.**  The campaign's
> staged decode reads 15.3 -> 24.7 t/s in **every** `--load-mode` once the loader has the
> `LLAMA_LOAD_ANON_MLOCK` arm (`PROGRESS.md` §S3.9: `auto`/`mmap`/`mmap+mlock`/`buffered`/`mlock`/`none`/`dio`
> all 24.7, one text `sha=d9abefe5f103`, copy overlap back to 86.5 % from 62.7 %).  Without it, `mlock`/`none`/
> `dio` read 16.5 — which is exactly what §2 measured and could not explain.  **So: run every arm below with
> either `-lm mmap` (the mapped family) or `LLAMA_LOAD_ANON_MLOCK=1` on top of the loader, and say which.**  The
> `s3/README.md` recipe's `-lm dio -lzm mlockr` pin (pin 4, the anti-bimodal one) now needs the arm alongside it.
>
> **§2's "re-take S2's numbers" is therefore not a re-derivation any more: it is a 2-arm confirmation.**  Do it
> (it is the cheapest thing here and it validates the box), but expect it to reproduce, not to refute.
>
> **The wider question this campaign uncovered is NOT yours — it is
> [`../host-memory-unification/`](../../../wip/host-memory-unification/README.md)** (the maintainer split it off
> 2026-12-03): one unified host-side allocation policy, the loader's async upload kept, the census of remaining
> `hipHostMalloc` users.  Your loader dependency is satisfied by the arm as it stands; do not expand it here.
>
> **Your scope is unchanged and now unblocked:** §2's six arms, §3's pool verdict (the maintainer's call), §4's
> correctness arms, and §6's wrap-up.  `DESIGN` §7.2/§7.3 still govern.  If you ship, the block `0014` amendment
> is the maintainer's decision, with `DESIGN` §7.2's S4 ladder.

Read this first, then `PROGRESS.md` (the phase record; §S3.4 is the measurement recipe and §S3.5 is where S3-b
landed), then `DESIGN-overlapped-kv.md` §2 (the mechanism), §6 (the correctness contract) and §7 (the ladder, and
§7.4b the value axis this campaign is judged on).  `s3/README.md` is the recipe in the form you will use it.

## 0. The state you inherit

| | |
|---|---|
| delivery repo | `~/llama-cpp-rdna-boosts`, branch **`wip/adaptive-kv-stage`** (pushed) |
| fork tree | `~/llama.cpp`, branch **`wip/adaptive-kv-stage`** at **r419** (`e5406151c`), **ONE commit** `498a21896` (S0 … S3.9 squashed 2026-12-03; the phase record is `PROGRESS.md`) |
| travel patch | `archive/work/adaptive-kv-stream-comparison/overlapped-kv-stage.patch` — the whole feature as one diff, cut against **r419**'s tree; sha256 `3149a30f…`, 133 032 bytes, 16 files `+1779 / −36`, produces tree `c932b8ff74…` (verified by worktree apply; the sha is unchanged from the r418 cut because r418→r419 moved no file this diff touches, only the base moved).  Re-read sha256/tree from the *Travel kit* table and from the file itself |
| r419 smoke | 24.7 t/s staged in `-lm mmap` and 24.7 in `-lm none` + `LLAMA_LOAD_ANON_MLOCK=1`, one text `sha=d9abefe5f103`, on a clean build of the r419 tree |
| loader precondition | **`LLAMA_LOAD_ANON_MLOCK=1`** (or `-lm mmap`).  The arm is an env opt-in on this branch, so a `-lm dio`/`none`/`mlock` arm *without* it reads the crippled 16.5 t/s and that is the old defect, not a regression (`PROGRESS.md` §S3.9) |
| nothing shipped | `patches/`, `release.json`, `TODO.md`, `rdna-boosts-all.patch` are untouched and **block `0014` is not amended**. Promotion is a maintainer decision and it is *not* taken yet |
| this box (1 R9700) | everything in `PROGRESS.md` was measured here.  A `-sm tensor` arm on this box is a **single-device split** — never read one as "the tensor split" |

## 1. What is established (do not re-derive)

* **S2 (decode through a 2-slot device ring)** is real and exact on the **dense** shapes: 63 k decode 15.3 → 24.7
  t/s in the S2 record, MTP 42.1 → 63.0, KLD 0.000000.  **But see §3 item 1 — the 24.7 does not reproduce here
  today and that must be settled before anything is promoted.**
* **S3-b (prefill through the same ring)** is implemented, exact (KLD 0.000000, top-p 100 %) and **a wash**:
  −0.05 % at 63 k, −0.1 % at 136 k.  The reason is measured: the in-place host read at prefill runs at/above the
  copy engine's 54.6 GB/s, so a staged convert is traffic-neutral.  **Do not propose it for promotion.**
* **On a QSA model (Qwen3.8-Flash-Next) the stage cannot engage at all**, and that is not a defect: its decode runs
  the **tile** family with a typed q8_0 instance that reads the cache raw (nothing is staged), and its prefill
  attention is **`ggml_flash_attn_qsa`**, a separate kernel that reads `K->data` directly.  So every
  "staged vs `LLAMA_KV_STAGE=0`" row on that shape in earlier notes is two identical arms.
* **The value axis is the CONTEXT CEILING, not the t/s** (`DESIGN` §7.4b).  On Flash-Next a **1 M-cell** context
  runs for ~118 MiB of KV VRAM at `--kv-window 8192` (expert arena 19.1 GiB, decode 61.9 t/s) where the *resident*
  configuration is refused its memory request and collapses to a 4.6 GiB arena (52.1 t/s).  Cell algebra, for
  planning: **14.4 KiB per cell** on that model (12.8 attention + 1.6 indexer), so `W` cells cost `W × 14.4 KiB`
  however deep the context runs, and the freed VRAM goes to the expert arena ~1:1.
* **The measurement recipe is mandatory** (`s3/README.md`): `-ub 4096`, `MOE_EXPERT_HEATMAP=load` **plus** the
  `.moe-heatmap` sidecar `chmod 444`, `-lm dio -lzm mlockr`, `-n 2000` twice, `HIP_VISIBLE_DEVICES` pinned.  Each
  pin exists because an arm was wrong without it; the signatures are tabulated there.

## 2. The ONE task that outranks the rest: re-take S2's decode numbers here

The campaign's headline (`15.3 → 24.7 t/s`, `+61 %`) was recorded on this box, and on this box today the same
command, with a census that matches the record **exactly** (`staged 1023 of 1024`, `fills 1 024 (114 686.25 MiB)`,
`FILL RATE 112.00 MiB in 2.152 ms = 54.6 GB/s`), reads **16.6 t/s** while the no-stage control reproduces the
recorded 15.3 exactly.  The arm is at the overlap edge (≈34 ms of copy per step vs ≈35 ms of compute), so the
*rate* is sensitive to anything that moves either side — and a two-GPU/three-GPU box moves both (per-device arenas,
the link, and `n_stage` per child).

Do, in this order, on the 3-GPU box:

1. **Reproduce or refute the single-GPU headline** (`-sm layer` is the honest single-device comparison; `-sm none`
   with one card is off the table here).  Record `ms/step` and the census per arm, not just t/s.
2. Then the arms that matter (`-sm layer` first, `-sm tensor` second):

| # | arm | why | pass |
|---|---|---|---|
| 1 | 63 k, `W 8192`, staged vs `LLAMA_KV_STAGE=0`, **`-sm layer`**, 3 devices | the headline, with the ring per device | staged ≥ no-stage by a margin that reproduces across 2 runs; `bad 0` at teardown |
| 2 | same at **`-sm tensor`** | DESIGN §6.2 declines the stage under a Meta KV — the refusal must be **visible** (`staged 0`, one INFO line), not silent, and the text must be unchanged | `staged 0 of N` + identical text vs the `-sm tensor` `LLAMA_KV_STAGE=0` arm |
| 3 | **experts fully VRAM-resident** (`-ncmoe 0`, no `-lme`) on Flash-Next | the ceiling case: no host tier, so the KV window's trade is pure VRAM | the window must still be flat at prefill and its decode cost ≤ the single-GPU figure |
| 4 | **experts host-resident** (`-ncmoe 48 -lme mirror`) on Flash-Next | the shape the window exists for; the arena is what the window buys | `1 M`-cell ceiling pair (`-c 1048576`, `W 8192` vs `W 0`), arena + decode recorded |
| 5 | **`--kv-window` + `--kv-attendance-pool on`** (the model's own `runme`) | the shipped runme currently resolves to the **window** and *declines the pool* with one WARN, so block 15's mechanism is never exercised there | record which won, on this box, per `-sm` mode |
| 6 | **pool alone** (`--kv-window 0 --kv-attendance-pool on`) vs **window alone** vs **resident** | the pool-removal decision (below) needs the three-way, on 3 devices | t/s + VRAM + pinned RAM for all three |

## 3. The pool decision (the maintainer will take it after your numbers)

The question to answer: **does the attendance pool buy anything that the window does not, and does it save VRAM?**

What is already measured here (one device, Flash-Next, 5.2 k tokens, `-c 32768`, `-ub 4096`):

| mechanism | device VRAM | pinned host | prefill | decode |
|---|---:|---:|---:|---:|
| resident KV (no window, no pool) | ~1.7 GiB (whole `-c`) | 0 | 2 306 | 53.8 |
| `--kv-window 8192` | **~118 MiB** | spill + its mirror | 2 168 | 50.6 |
| `--kv-attendance-pool on` | **204.4 MiB** + 408 MiB mirror | 408 MiB | 1 756 | 40.5 |

So **yes, the pool saves VRAM** — that is its design point (a 204 MiB device tier instead of the whole cache) — but
on this shape it is **larger than the window in device VRAM and slower at both phases**, and the two are mutually
exclusive with the **window winning the pair**.  Its one structural advantage is the case the window cannot serve:
under `-sm tensor` the window's stage is declined (Meta), so the pool is the only one of the two that has a
3-device/tensor-split story.  That is what your arm 6 has to settle.  Do **not** delete anything; the decision and
the block change are the maintainer's, and removal would be a `patches/` change with its own record.

## 4. The remaining correctness arms S2 owes (unreachable on one device)

`DESIGN` §7.3, all still owed: **park/defrag** (a two-request server arm over a long common prefix — `block 0012`'s
park reaches `0014`), **state save/restore** (`scripts/gate-state-pipe.sh`), **context shift / `seq_rm`**
(`gate-ckpt-reuse.sh`), **the pool arm** (`scripts/gate-kv-residency.sh`), and **`-sm tensor`'s refusal** (arm 2
above).  Each passes on `bad 0` from `LLAMA_KV_STAGE_VERIFY=1` plus text identical to the no-stage arm — and note
`--verify` costs a second pass, so never time that arm.

## 5. How to run it here (the exact recipe)

```bash
# build (canonical tree; the delivery's own script, ROCm 10.2, gfx1201)
cd ~/llama.cpp && ~/bin/build-llama-rocm

# the harness: one arm, one process, every pin applied (see s3/README.md for why each one matters)
cd ~/llama-cpp-rdna-boosts/archive/work/adaptive-kv-stream-comparison/s3
P12=~/.cache/rdna-boosts/s3prompts/prose12.txt      # 63 015 tokens; prose26 = 136 k
MODEL=/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  CTX=131072 UB=4096 B=4096 WINDOW=8192 HIP_VISIBLE_DEVICES=0,1,2 \
  ./run.sh arm-name "$P12" 2000 -- --split-mode layer

# the census (C3, non-vacuity) and the mechanism
LLAMA_KV_STAGE_DEBUG=1 ... | grep "KV stage"        # staged/fills/waits/bad + FILL RATE
GGML_CUDA_FA_STAGE_PROBE=1 ... | grep "fa-probe"    # which FA kernel, and why begin declined
LLAMA_KV_STAGE_VERIFY=1 ...                         # mirror byte-compare (never timed)

# the local test hook for a refused fill
LLAMA_KV_STAGE_MIRROR_FAULT=1 ...                   # one WARN, n_stage 0, run completes on today's path
```

**On this box the heatmap pin is not optional** (`MOE_EXPERT_HEATMAP=load` + `chmod 444` on
`<model>.moe-heatmap`), and `-lm dio -lzm mlockr` is what stops the bimodal decode.  Lock the sidecar *before* the
first arm: on the 1-GPU box the family advanced it on **every** run until it was made read-only
(sha256 `3c5106ba…` at the time of writing).

## 6. What "done" looks like, and what to leave behind

1. A filled-in table for §2's arms 1-6 (t/s, ms/step, census, VRAM, pinned RAM), two runs each.
2. `bad 0`, `takeover` and `faults` clean, `scripts/check-gpu-faults.sh` clean on every log you quote.
3. A verdict on the pool: **keep / retire / keep-for-tensor-split-only**, with the three-way numbers behind it.
4. A ruling on S2's headline: reproduced, or a corrected number with its cause.
5. `PROGRESS.md` §S3.6 (your section) + `wip/CAMPAIGNS.md` updated, and — only if the maintainer decides to promote —
   the block `0014` amendment, which needs `scripts/validate-set.sh`, `gate-kv-residency.sh`,
   `gate-prefill-logits.sh`, `gate-kv-admit.sh`, `check-offline-tests.sh`, the `all` build at the tip and
   `check-shlib-symbols.sh` (the S4 row of `DESIGN` §7.2 is the full ladder).
6. The stage's env vars owe `DIAGNOSTIC.md` §17.0 rows **when** (and only when) the mechanism lands in the delivery:
   `LLAMA_KV_STAGE`, `_SLOTS`, `_AHEAD`, `_PREFILL`, `_DEBUG`, `_VERIFY`, `_MIRROR_FAULT`, `_ALIAS`, plus
   `GGML_CUDA_FA_STAGE_PROBE`.

## 7. Hazards that have already bitten this campaign (do not repeat them)

* A **header change is a ~25-TU recompile**; keep diagnostics in `.cu` files and batch header edits.
* A **`GGML_LOG_INFO` vararg mismatch segfaults in `strlen`** (`%s` reading an int).  Count them.
* `-lv 3` corrupts a text hash and adds no census; `-n > 200` text is a coin flip (use the KLD arm or
  `scripts/textbasin.sh`); `-ub 512` is not a rate; a decode number below 2000 tokens is noise on this family.
* Never source a fill from the region's host mapping (30 GB/s while compute runs); the source is the `thp` mirror.
* A mirror growth bumps `ggml_cuda_graph_mem_freed` (a capture bakes the address).
