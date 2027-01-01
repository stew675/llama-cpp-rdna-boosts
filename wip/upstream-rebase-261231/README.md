# CAMPAIGN — re-base the `v20-96585a55b-r722` delivery set onto the 2027-01-01 upstream snapshot (`2836c22f3`), by ping-pong ladder

**Status: IN FLIGHT (started 2027-01-01).**  Tracked by GitHub issue
https://github.com/stew675/llama-cpp-rdna-boosts/issues/710.

**Delivery-repo branch:** `rebase-261231` (keep `main` stable; merge at promotion).
**`~/llama.cpp` branches:** `master` = `2836c22f3` (pristine mirror), `rebase-261231/up` (pristine hop anchor),
`rebase-261231/carry` (union tree under construction), `rebase-261231/set` (re-cut, at structural stops),
`rdna-boosts` untouched at the released tip (`42ffd8504`) until promotion.

Method and binding traps are carried from
[`archive/work/upstream-rebase-261227/`](../../archive/work/upstream-rebase-261227/README.md) and its
predecessors; read its `PROCEDURE.md` and `TRAPS.md` first.  This campaign's `PROCEDURE.md` is the
delta-specific operating manual, `HOP-PLAN.md`/`.tsv` the split of the 139 commits, `CONFLICT-MAP.tsv` the
87 shared files, `DECISIONS.md` the open questions, `LEDGER.md` the hop record.

---

## 0. THE DIRECTIVE — the maintainer's standing instruction, binding on every step

The delivery diverges from upstream deliberately in kernel fusion, BF16, adaptive MTP, tensor split, hybrid
all-reduce, chunked GDN, flash attention, MMQ quants, host-resident MoE cache, qwen4exp, streaming KV, PLE table
handling and more. **Where they disagree, the delivery wins unless a measurement says otherwise.**  The goal is
a **functional union** of the feature set that preserves the delivery's performance and numeric properties.

### 0.1 THE DIRECTION — the one rule that decides every conflict

> **We are ADDING upstream's new features to the delivery. We are not replacing the delivery's features
> with upstream's.**

1. **Union beats choice** — second matcher, second arm, widened signature with a default, guarded branch, extra
   table row, new enum value: keep both.  A real *choice* exists only where the two cannot coexist in one TU —
   then keep the delivery's mechanism and add upstream's **capability** to it (`PROCEDURE.md` §0).
2. **A delivery override is presumed load-bearing.**  The burden of proof is on the removal and the evidence bar
   is `AGENTS.md` rule 13: an **op-level** read on the shapes the code serves (`test-backend-ops perf`, a kernel
   census, a VGPR/LDS read) — never an end-to-end `llama-bench`, never a gate ladder.
3. **Never resolve a region wholesale** (`--ours` / `--theirs` on a file, a whole-file `merge-file` take, or
   "take upstream's version and re-apply our diff").  Enumerate the differing lines and classify each:
   `added upstream capability` · `union` · `decision D7xx`.
4. **BF16 is a first-class requirement**, not a tradable optimisation.
5. **Anything unmeasurable here is OWED, never assumed.**  Keep the delivery code, record the owed A/B in the
   ledger and `TODO.md` (ask first per `AGENTS.md` rule 16), and say so.

---

## 1. The two reference points

| what | where | value |
|---|---|---|
| the delivery set being re-based | `release.json` | **`v20-96585a55b-r722`**, 21 default blocks (20 official `0000`–`0019` + temporary `0300`), 0 optional, tip `42ffd8504`, tree `dde18b77f21fffd1aec52ec9963cb477419cd3c7` |
| the old base | `release.json.base` | **`96585a55b`** |
| the new upstream snapshot | `~/llama.cpp` `master` | **`2836c22f3`** |
| **the upstream delta to carry** | `git log --reverse 96585a55b..2836c22f3` | **139 commits**, 466 files, +154 511 / −8 898 (incl. vendor cpp-httplib) |
| files the delivery touches | `git diff --name-only 96585a55b 42ffd8504` | 1550 |
| **files both sides touch** | [`CONFLICT-MAP.tsv`](CONFLICT-MAP.tsv) | **87** |
| **wholesale-merge conflicts** | [`work/wholesale-merge-conflicts.txt`](work/wholesale-merge-conflicts.txt) | **33** |

The ordered hop split is [`HOP-PLAN.md`](HOP-PLAN.md) / [`HOP-PLAN.tsv`](HOP-PLAN.tsv) (8 hops over 139 commits).
Re-derive the maps with [`tools/scope.py`](tools/scope.py).

## 2. The named risks for this delta

* **DFly2 native drafting** (`f9400339c`, 100, 15 shared; `7d9b57b78`, 125, 6 shared) — `common/speculative.cpp`,
  `src/llama-context.*`, `src/llama-graph.*`, `src/models/*`, `common/arg.cpp`; union with adaptive MTP.
* **`llama_moe_cache` disk-backed host cache** (`df263f8d2`, 17, 15 shared) — upstream cache vs delivery CUDA
  `moe-expert-cache`; keep separate/dormant (D402/D302 carry).
* **Graph arenas per topology** (`9965d267d`, 138) — `llama-context.*`, `llama-graph.*`, compute-buffer sharing;
  likely structural stop; union with delivery r563 Meta draft compute-buffer sharing / graph arena code.
* **CUDA kernel spine** — MMVQ config refactor (`8899c4972`), MoE MMQ pipeline (`5f7397193`), F8_E4M3 MMQ
  (`e87e6459b`), misaligned MUL_MAT pairs (`46974534e`), counting-sort expert scan (`879dd6d17`), FA F16
  accumulator overflow (`12994e6f6`), HIP WMMA mmq-few (`333ab2e26`), Inkling2 BF16 fusions (`7635c1fd4`),
  DSV4 HC changes, fusion debug API (`0447d8f3f`; `fusion.cu/.cuh` are delivery-deleted — port into
  `ggml-cuda-try-fuse.*`, T-80).
* **dflash output-row slicing** (`f7415fd02`), **RoPE K-shift magnitude** (`d28954c3c`), **SWA `--swa-full`**
  (`fb89eb95f`), **server prompt-cache/queue** changes, **mtmd Granite Docling V2**, **split-mode / model
  additions** (BitNet, MiniCPM-o 5.5, K-EXAONE MTP, plamo2).
