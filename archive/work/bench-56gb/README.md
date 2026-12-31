# archive/work/bench-56gb - the small-box rig and its run matrix

**Status: ARCHIVED (2026-12-27, r666 close-out) - the rig works and produced every number in this record
(2026-11-05), plus the r666 cgroup-rig runs recorded under *Close-out* below.  The two memory-control utilities
moved to [`../../../utilities/ballast/`](../../../utilities/ballast/README.md).  Nothing here is in `patches/` and
this is NOT a release gate.  The owed-run audit and what was not run are in *Close-out*.**

**What this is.**  The machine that has to reproduce `briansp2020`'s 56 GB-container numbers has 93 GiB of RAM;
his box has 59 GiB.  A cgroup alone is not enough, because every sizing decision in the delivery reads
`/proc/meminfo`, which inside a memory cgroup reports the HOST.  So the rig constrains both:

1. the server runs in a systemd scope with `MemoryMax=56G` and `MemorySwapMax=0` (the container shape);
2. a ballast process OUTSIDE the scope allocates and MLOCKs a chosen amount of RAM, which moves `MemAvailable`
   to the value the target box would report.  31 GiB of ballast puts this host at 57.3 GiB, i.e. a 59 GiB box.

Part 2 is also a standing demonstration of the defect `host-expert-coverage/` exists to fix: once the loader reads
its own cgroup, the ballast stops being needed for sizing and stays only as a memory-pressure control.

## Files

| file | what it does |
|---|---|
| `run.sh` | starts a launch script inside scope `<tag>`, logs to `runs/<tag>/server.log`, samples `memory.current` into `runs/<tag>/mem.txt` |
| `measure.sh` | health, three 600-token decode passes, one 50k prefill, one 179.5k prefill, then `memory.peak` and the cgroup anon/file split |
| `bench.py` | `/completion` client that prints the server's own `timings` (prompt and predicted t/s), plus a bounded `health` poll |
| `gen_prompt.py` | writes `prompt_short.txt` and `prompt_long.txt` (179.5k tokens on this model).  `prompt_50k.txt` (used by `measure.sh`) is its first ~250 000 characters, cut at a line boundary: `awk 'BEGIN{n=0} {if(n>=250000) exit; print; n+=length($0)+1}' prompt_long.txt > prompt_50k.txt` |
| `runme-56gb-tier.sh` | the parameterised launch script: `[LME] [SINK] [DIO] [SPAN] [RANK] [HEATMAP] [SERVER]` as **positional arguments** (see the trap below) |
| `parity-arm.sh` | one arm end to end: drop the page cache, start the scope, wait healthily (bounded), three 600-token decode passes, **two** 50k prefill passes, `/proc/<pid>/io` storage deltas per stage, the census, stop.  Writes `runs/<tag>/{parity.txt,server.log,mem.txt}` |
| `parity-matrix.sh` | an arm list (`TAG LME SINK DIO SPAN RANK SERVER` per line), one arm at a time, never in parallel |
| `parity-summary.py` | the whole matrix as one markdown table (`gen3`, `pp50k#1/#2`, the **transition tail**, MiB/request, fills, demoted, reuse) |
| `pp-analysis.py` | one log: per-pass processing vs `prompt eval time`, and the events (rearm/evict/rerank) that fill the gap |
| [`utilities/ballast/`](../../../utilities/ballast/README.md) | the moved memory-control utilities: `ballast.c` allocates and `mlock`s N (fractional) GiB of anonymous host RAM; `gpu-ballast.c` holds a fixed (fractional) GiB or `--leave-free <GiB>` of VRAM on one HIP device with eviction re-touch and SIGINT/SIGTERM release. Build commands and caveats are in the tool README; they are no longer inside this campaign. |
| `runme-56gb-mirror.sh` | the host-expert config the campaigns compare against (`-lme 47`, `RAM_PCT=0`, KV pool off) |
| `RESULTS.md` | the measured matrix |

`SERVER` in `runme-56gb-mirror.sh` points at the scratch checkout's build
(`$HOME/llama.cpp/build-rocm/bin/llama-server`), because this repo is the delivery set and not the tree you
build.  Override it with `SERVER=` for any other build.

## Procedure

```sh
# from the repository root: build the moved utilities there
gcc -O2 -o utilities/ballast/ballast utilities/ballast/ballast.c
# gpu-ballast (the VRAM holder): see utilities/ballast/README.md
cd archive/work/bench-56gb
python3 gen_prompt.py

../../../utilities/ballast/ballast 31 &   # outside the scope: MemAvailable -> about 57 GiB
grep MemAvailable /proc/meminfo

# optional: emulate a card with less VRAM (one process per card, outside the server)
HIP_VISIBLE_DEVICES=0 ../../../utilities/ballast/gpu-ballast --leave-free 16 &   # leave 16 GiB on GPU 0
# or reserve a fixed amount: HIP_VISIBLE_DEVICES=0 ../../../utilities/ballast/gpu-ballast 12

# before any start-time comparison, drop the page cache (INVARIANTS.md, r215 item 8)
echo 3 | sudo tee /proc/sys/vm/drop_caches

./run.sh H ./runme-56gb-mirror.sh
python3 bench.py 8033 health            # returns as soon as the server answers, bounded
./measure.sh H long
timeout 20 sudo systemctl stop bench-H.scope
kill %1                                 # the ballast
```

No blind `sleep`s: `bench.py <port> health` polls and returns on the first healthy answer, `measure.sh` prints
each row as it lands, and every blocking command above is wrapped in `timeout`.  A full row is about 4 minutes on
a warm page cache (13 to 30 s of load plus pool fill, 3 x 8 s decode, 26 s for 50k, 100 s for 179.5k).

## Invariants

* one model load per run: the pool, the arena and the KV pool are all decided at load;
* `-lv 4` always, otherwise the loader's placement lines are INFO and invisible and the tier is unknown;
* greedy output compared across configs; a transport change must be bit-identical, only a placement change may
  differ in t/s;
* keep the order fixed (decode, 50k, 179.5k): the 179.5k is a SECOND pass, so a non-mirror tier gets its
  remainder page-cached by then and the 50k row is the honest first-pass number;
* record from `runs/<tag>/server.log`: `plan_host_expert_placement`, `pool_clamp_slots_to_ram`,
  `host pool ... -> n/N slots`, `alloc_all_locked` (arena size), `SLAB_INIT`, the KV pool stats line;
* `LLAMA_KV_POOL_STATS` and `/proc/<pid>/io` (needs root, the server runs in the scope) are the two ways to show
  that a tier is doing its job; a mirror does 0 MiB per pass.

## Close-out (2026-12-27, r666)

The campaign is closed and archived at `archive/work/bench-56gb/` with no stub.  The two ballast utilities moved to
[`utilities/ballast/`](../../../utilities/ballast/README.md); `scripts/gate-host-read-transport.sh`'s default
`BALLAST` path/build hint and `COMMUNITY-CONFIG.md` were repointed with them.

### r666 cgroup-rig results (already obtained)

Recorded in full in [`benchmarks/2026-12-27-host-expert-coverage-cgroup.md`](../../../benchmarks/2026-12-27-host-expert-coverage-cgroup.md)
(`WORKLOG.md` 261227.017, `INVARIANTS.md` r666).  On the 56 GiB cgroup rig (`run.sh` with
`MemoryMax=56G MemorySwapMax=0`, host `MemAvailable` ~78 GiB; model Flash-Next GSQ-RCO-IQ3_S, 47 962.5 MiB = 46.84 GiB host set, 1 x R9700, 1024 MiB arena, `MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`):

| run (`runs/`) | scope / knobs | placement available | budget | RESOLVED verdict |
|---|---|---|---|---|
| `cov-auto` | 56 GiB cgroup, default `MOE_HOST_LIMIT_FRAC=80` | **57 060.4 MiB = 55.7 GiB** | 45 648.3 MiB (auto) | `COMPLEMENT 488/512 slots (95.3 % coverage)`, fills buffered |
| `cov-auto90b` | 56 GiB cgroup, `MOE_HOST_LIMIT_FRAC=90` | **57 189.4 MiB = 55.8 GiB** | 47 962.5 MiB (whole set) | `NEAR-MIRROR 510/512 slots (99.6 % coverage)`, 2 slots left in the 1 024 MiB arena |
| `cov-lme52` | 56 GiB cgroup, `-lme 52` | **57 191.2 MiB = 55.9 GiB** | 53 248.0 MiB explicit | `MIRROR 512/512 slots (100.0 % coverage)`, fills buffered |

(`runs/cov-auto90` is also present: its log reads 57 154.9 MiB available and 45 724.0 MiB budget -
the same 80 % arithmetic as `cov-auto`, so `cov-auto90b` is the `MOE_HOST_LIMIT_FRAC=90` arm.)

The placement line therefore reads **55.7-55.9 GiB** inside the 56 GiB cgroup instead of the host's ~78 GiB.  The
default `-lme auto` with `MOE_HOST_LIMIT_FRAC=80` still lands **partial**: 44.6 GiB < the 46.84 GiB set, `COMPLEMENT
488/512`; a mirror needs `MOE_HOST_LIMIT_FRAC >= 86`, or explicit `-lme 47` / `-lme mirror`.  Explicit `-lme 47` and
`-lme 52` resolve `MIRROR 512/512`; `-lme 52` prints the loader guard WARN naming the set size, byte coverage, the
mirror value `-lme 47`, and available memory:

```
host expert budget: -lme 52 (52.0 GiB) against a host expert set of 47962.5 MiB (46.84 GiB): would cover
100.0 % of the set (the whole set); -lme 47 (47.0 GiB) would cover the whole set (a MIRROR).  Available
memory: 57191.2 MiB (55.9 GiB).
```

### Owed-run audit

| owed item | verdict | reason / evidence |
|---|---|---|
| `-sm tensor` mirror rows | **closed (refuted)** | `archive/work/host-expert-mirror/` step 6; campaign capped 2026-11-05 (`RESOLUTION.md`). No open owner. |
| KV pool high-hit-rate 32k/64k rows | **closed / moot** | `archive/work/kv-residency-cleanup/` §2.4 closed at r247 (`TODO` #313): the attendance-pool size is derived from the model and legacy numeric values are accepted-and-ignored; the 179.5k row (`hits 8408 (4.27 %)` of 196 896 ids; +2.3 GiB host / +2.3 GiB VRAM, prefill 0 to -17 %, decode neutral) is recorded, and the 86 % A17 figure is a coverage-reporting question, not a sizing knob. |
| split sweep `(pool, arena) = (47, auto), (44, auto), (40, 26), (34, 32)` | **partly measured; explicitly paired arms genuinely remaining (not run)** | `(47, auto)` and `(44, auto)` are covered by the `archive/work/host-expert-parity/` crossover on this rig (mirror / auto / `-lme 44` / `-lme 36`); `host-expert-split/` was promoted/closed at r224 and `TODO` #280 closed at r231. The explicit paired arena `(40, 26)` / `(34, 32)` arms were never measured and no open campaign owns them; running them is a 200k-context 56 GiB-rig sweep and needs a decision whether the post-r224/post-r666 tree makes them worth it. |
| `MOE_HOST_POOL_H2D=0|1`, `MOE_HOST_POOL_ALLOC=thp|portable` | **closed** | `archive/work/host-expert-mirror/RESOLUTION.md`: the alloc shape and H2D switch move no transport on either arm. |
| 93 GiB control row (no cgroup, no ballast) | **measured (placement/verdict control, this close-out)** | 2026-12-27, `llama-cli`, Flash-Next GSQ-RCO-IQ3_S, 1024 MiB arena, `MOE_EXPERT_HEATMAP=load`, `HIP_VISIBLE_DEVICES=0`, `ROCBLAS_USE_HIPBLASLT=0`, no scope/ballast: placement available **81 994.4 MiB = 80.1 GiB**; default auto budget whole set 47 962.5 MiB; `RESOLVED: MIRROR 512/512 slots (100.0 % coverage)`, fills buffered. Full decode/prefill performance not re-measured (not needed for the emulation-arithmetic control). |
| cold-page-cache arm for the mirror row | **not run (expensive; needs decision)** | Every 2026-11-05 matrix row was warm. A cold mirror row is a full 56 GiB-scope run (~4 min, including a 179.5k prefill) plus page-cache drop, and the tree/model/runner have moved since r215, so it needs a methodology decision before it would be comparable to the old table. |

No `TODO.md` item was added or closed in this close-out.

## Traps (measured, both cost a pass)

* **`sudo` resets the environment**, and `run.sh` starts the launch script inside `sudo systemd-run --scope`:
  an exported `LME=44 SINK=0 ./run.sh ...` reaches **nothing** and silently runs the defaults (which looks
  plausible).  That is why the knobs are positional arguments, why `parity-arm.sh` prints
  `applied tier: slots=N/512` read back from the server's own placement log, and why `SERVER` is argument 7.
* **Never hash llama-cli text taken with `-lv 4`**: its statistics lines interleave into the generated text, so
  identical output hashes differently.  `-lv 4` is for the census, not for `scripts/extract-generated.py`.
* The page cache decides a non-mirror tier's first prefill (the band-transition tail): quote the pair and
  never one rep -- the same arm moved 1 810 -> 1 329 t/s between reps in one session
  (`archive/work/host-expert-parity/RESULTS-2026-11-07-radix.md` §3).
* `ballast` takes a **fractional GiB** (`./ballast 32.4`): a whole-GiB step is ~1 GiB of `MemAvailable`, and the
  emulation needs 57.2 GiB (a 59 GiB box), not 55.3.

## Caveats

* swap is enabled on this host (157 GiB).  Anything meant to be non-reclaimable must be `mlock`ed or it is not an
  emulation of a pinned byte.
* page cache is shared between the scope and the host, so a warm cache flatters the first pass of a non-mirror
  tier.  Drop it when the number matters, and say in the row whether it was cold.
* the rig emulates a small box, not a slow one: the NVMe here is faster than most, so absolute prefill numbers
  are optimistic; the tier comparison is what it is for.
