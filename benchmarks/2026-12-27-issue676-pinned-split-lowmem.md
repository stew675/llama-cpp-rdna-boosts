# Issue #676: the pinned cache-off routed split and the 16 GiB recommendation (r673)

**Date** 2026-12-27.  **Tree** `5e23236c5f48c2dc2c1b08c9987598727f23d4ec` (release `v20-9c6a37dab-r673`,
derived tip `76b7e08ef`).  **Models** the reporter's exact
`Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS` (one shard split, 15.5 GiB text weights + PLE shard)
and NemoChonk UD-Q8_K_XL for the existing exactness anchor.  **Hardware** gfx1201 1 x R9700 and gfx1100
(`fingon`) RX 7900 XTX.  The 16 GiB card was emulated on gfx1100 with
`utilities/ballast/gpu-ballast --leave-free 15.95` (the same free-VRAM figure as a 16 GiB RX 7800 XT).

## What the reporter reported

Issue #676 (`@zbldr`, gfx1101 RX 7800 XT 16 GiB, ROCm 10.2, `-ncmoe 8 --host-experts pinned`, 192k q4_0 KV,
draft-mtp n_max 3) saw a 15-22 % prefill/decode regression from r662 to r669 and bisected it to the three r664
hunks in `ggml/src/ggml-backend.cpp`.  Their build carries a 6-line `common/arg.cpp` toggle that routes
`--moe-cache-mib` to upstream `llama_moe_cache` (`ClassLRU`) when `MOE_EXPERT_CACHE_MIB=0`, so that arm is
running upstream ClassLRU rather than the delivery arena.  Their logs show the r664 symptom exactly:
`split-after-down prefetch: 16 down-table split(s) ... graph has 35 splits` before r664 against `8 ... 27`
after it, and reverting r664 restores r662 performance.

## What the code actually did

`Qwen4-35B-A3B` (Swift) has `n_ff = 512 < n_embd = 2048`, the same direction as Flash-Next; the reporter's
note that `n_ff >= n_embd` was reversed.  Its per-expert table sizes are down 110 MiB, gate 66 MiB and up 66
MiB.  The pre-r664 `ne[0] > ne[1]` test therefore matched **gate and up** and missed the real down table, while
r664's `strstr(name, "ffn_down")` matched **down only**.  On 8 host layers that is 16 vs 8 split boundaries;
the name rule alone also merges gate+up into one larger split set.  `Flash-Next` is the same geometry
(`n_ff = 640 < n_embd = 2560`) so the old test was wrong there too, but its slab-backed transport has room for
the merged set; the Qwen4 16 GiB pinned shape is where the merged set is the wrong trade.

## Fix (block `0019`)

The r664 name rule stays for the **delivery cache active** path (it measured slightly better there and on
slab-backed Flash-Next), while the **cache-off (streamed host-table)** path closes a split after every routed
host-weight op again (gate, up and down), restoring the per-table split granularity on pinned low-VRAM runs.
Pool-backed masters still skip the split.  `GGML_SCHED_SPLIT_AFTER_DOWN=0` still disables all of it.  No new
block, env var, CLI option, `#define` or numeric register row; scheduler-only and exact.

## Reproduction and measurements

**Exact Swift model, gfx1100 16 GiB emulated (ROCm 10.2), reporter flags** (`-c 196608 -ctk/ctv q4_0 -fa on
-fit off -ngl 99 -ncmoe 8 -np 1 --load-mode dio --lazy-mode on --host-experts pinned --moe-cache-mib 1536
--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-ubatch 128 --draft-p-min 0.65 -ub 512 -b 4096
--reasoning-effort xhigh`), `MOE_EXPERT_CACHE_MIB=0` + reporter arg toggle = upstream ClassLRU control.
Server turns, `n_predict=256`, greedy seed 42, cached-prefix follow-up 571 tokens:

| arm | cold 3977-token pp (t/s) | 571-token hit pp (t/s) | gen (t/s) | split log |
|---|---:|---:|---:|---|
| ClassLRU, r664 name-down split | 1618-1631 | 1027-1041 | 165.7 / 262.7 | 8 / 27 splits |
| ClassLRU, r673 cache-off per-table split | **1654-1663** | **1043-1056** | 167.0 / 262.2 | 24 / 43 splits |
| ClassLRU, `GGML_SCHED_SPLIT_AFTER_DOWN=0` | 1602-1618 | 1028-1043 | 165.7 / 258.8 | no split line |

The reporter's ~17 % gfx1101 delta did **not** reproduce on gfx1100 or gfx1201 (on gfx1201 exact-model cold
572-token llama-cli runs, name-down 1263-1277, gate/up 1268-1270, per-table 1264-1271, split-off 1279-1281
t/s: all within ~1 %), so the gfx1101 magnitude remains the reporter's hardware measurement; the mechanism and
the 8 -> 24 split change reproduce exactly.  Default vs `GGML_SCHED_SPLIT_AFTER_DOWN=0` greedy text is
identical (`79 chars sha=8dbb49155be7`, exact Swift, cache-off).  The existing numeric anchor also still
reads `117 chars sha=77e8cc853f26` on NemoChonk UD-Q8_K_XL default vs `=0`.

**Delivery arena vs upstream ClassLRU on the reporter's low-memory shape (gfx1100, 16 GiB emulated).**  Fresh
server per arm, exact Swift model, 5 x 256-token sustained turns after a 1137-token warm-up (fresh prompt 512
then four cached-prefix turns), step bookkeeping via `/completion` timings:

| config | arena / cache | sustained gen (t/s) | relative vs ClassLRU |
|---|---|---:|---:|
| upstream ClassLRU `-ncmoe 8 --host-experts pinned --moe-cache-mib 1536` | 1533 MiB ClassLRU | 173.74 | 1.000x |
| delivery arena `-ncmoe 8 --host-experts pinned --moe-cache-mib 1536` | 1535 MiB plain raw arena | 173.28 | 0.997x |
| delivery arena `-ncmoe 8 --host-experts pinned` (no `--moe-cache-mib`; auto) | **1854 MiB** auto plain arena | **175.04** | **1.007x** |
| delivery arena auto + `--spec-draft-mtp-vocab auto` | 1854 MiB auto plain arena | **180.82** | **1.041x** |

On the explicit-1536 low-memory path the delivery arena already matched upstream ClassLRU while beating it
on prefill (cold 3977-token pp 1678 vs 1618-1631, hit-571 pp 1057-1078 vs 1027-1041).  Dropping the explicit
`--moe-cache-mib` lets the delivery auto arena use the VRAM it can bound (1854 MiB instead of 1535 MiB, still
with the plain no-slab fallback) and adding the r668 opt-in `--spec-draft-mtp-vocab auto` raises sustained
decode to **180.8 t/s**, ~4 % above the ClassLRU baseline.

## Recommendation delivered to the reporter

Keep `-ncmoe 8 --host-experts pinned` and the rest of the reporter's flags, but **drop
`--moe-cache-mib 1536`** (let the delivery arena auto-size; on their 16 GiB shape it resolves to ~1854 MiB
with the plain fallback) and add **`--spec-draft-mtp-vocab auto`**.  On the emulated 16 GiB exact shape that
beats their ClassLRU configuration by ~4 % sustained decode and ~3-4 % prefill.  Upstream `llama_moe_cache`
remains dormant and is not supported as a mixed configuration; the recommendation uses the delivery arena.
