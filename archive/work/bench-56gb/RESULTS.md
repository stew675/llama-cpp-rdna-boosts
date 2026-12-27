# measured matrix, 2026-11-05 (close-out 2026-12-27, r666)

Machine: one R9700 (gfx1201, 32 GB), ROCm 10.1, 93 GiB host RAM.  Every row: server in a
`MemoryMax=56G`/`MemorySwapMax=0` scope, 31 GiB mlocked ballast outside it so `MemAvailable` reads 57.3 GiB
(a 59 GiB box, i.e. `briansp2020`'s).  Model `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`, draft
`mtp-...-shared-Q4_K_M`, `-c 204800`, `-ctk/-ctv q8_0`, `--parallel 1`, one load per run, greedy.  Build: the
block 15 tip (`790686b53`); the pool fill and THP pinning are the r215 shape.

Host expert set as the loader counts it: **47962.5 MiB = 46.84 GiB** (144 tensors x 512 experts).  PLE
(`per_layer_token_embd`, 26.8 GiB) is lazy-read and never resident; the dense weights (4.2 GiB) are in VRAM.

| run | host expert tier | ub | KV pool | decode t/s | prefill 50k | prefill 179.5k | sec | host anon |
|---|---|---|---|---|---|---|---|---|
| A | `-lme 47` + `RAM_PCT=0`, mirror 512/512 | 2048 | 16384 | 80.8 | 1749 | 1456 | 123.3 | 50.7 GiB |
| B | mirror | 6144 | 16384 | 81.1 | 2061 | 1814 | 99.0 | 51.2 GiB |
| C | mirror | 2048 | off | 80.0 | 1798 | 1565 | 114.7 | 48.4 GiB |
| D | mirror | 6144 | off | 78.5 | 2080 | 1820 | 98.6 | 48.9 GiB |
| E | mirror | 6144 | 65536 | 80.7 | 1957 | 1630 | 110.1 | 51.3 GiB |
| F | `-lme 47`, `RAM_PCT=50` -> 473/512 (92.4 %) | 6144 | off | 76.6 | 1061 | 1733 (*) | 103.6 | 45.6 GiB |
| G | `auto` -> 46858.8 MiB (97.7 %) | 6144 | off | 75.6 | 1443 | 1795 (*) | 100.0 | 47.8 GiB |
| H | `-lme 47` + `RAM_PCT=0`, mirror (the field config) | 6144 | off | 78.5 | 1941 | 1802 | 99.6 | 48.9 GiB |
| J2 | `-lme 51`, default ceiling -> 93.6 % | 6144 | off | 74.9 | 1770 | 1762 | 101.9 | 46.1 GiB |
| K | the model `runme` as shipped (`auto` 98.1 %, kvpool, `-cram 6144`) | 6144 | 16384 | 78.0 | 1869 | 1489 | 120.6 | 50.2 GiB |
| Z | `-lme 52` | 6144 | off | refused at argument parse | | | | |

(*) second pass: the non-pooled remainder was page-cached by then, so the 50k row is the honest first-pass number.

Reference rows from `briansp2020`'s box, same model, 56 GB container, `-c 204800`, 201.7k prompt
([PR #267 comment](https://github.com/stew675/llama-cpp-rdna-boosts/pull/267#issuecomment-6644149816)):

| his run | decode t/s | prefill |
|---|---|---|
| the model `runme`, `--load-mode mmap` | 53.4 / 66.4 | 252 s, 799 t/s |
| the model `runme`, `--load-mode dio` | 81.4 / 86.7 | 170 s, 1188 t/s |
| his branch (`--host-experts mmap`) | 82.7 / 81.7 | 104 s, 1949 t/s |

What the matrix supports, per campaign:

* **coverage**: `auto` on a 59 GiB box is 97.7 % (80 % of 57 GiB against a 46.84 GiB set) and can never mirror;
  a ceiling shave to 92.4 % halves the first prefill; `-lme 52` is refused (>90 % of `MemAvailable`) and `-lme 51`
  is accepted and then shaved to 93.6 %, which costs 5 % decode and 9 % prefill.  `-lme 47` + `RAM_PCT=0` is a
  mirror, 0 MiB of drive reads during prefill, and it is the only row at 100 %.
* **mirror transport**: the `-ub` dependence (1456 at `-ub 2048` against 1814 at `-ub 6144` with the KV pool) is
  the staging copy's amortisation, not a compute change; the 179.5k pass streams about 1.36 TB.
* **split**: coverage 100 / 97.7 / 93.6 / 92.4 % gives prefill 1941 / 1443 / 1770 / 1061, i.e. the cliff is the
  miss path (about 125 MB/s) and not the split.
* **KV pool** (feeds `kv-residency-cleanup/` §2.4): at `-c 204800` the pool reports `hits 8408 (4.27 %)` of
  196 896 ids; +2.3 GiB host anon, +2.3 GiB of arena VRAM, prefill 0 to -17 % depending on `-ub` and `-cram`,
  decode neutral; 65536 cells is worse than 16384.
* everything fits a 56 GiB container: peak charge reaches the limit only through reclaimable page cache, anon
  stays at 48.4 to 51.3 GiB, so the field config leaves about 7 GiB.

## Close-out (2026-12-27, r666)

The campaign is archived at `archive/work/bench-56gb/`; the two ballast utilities moved to
[`utilities/ballast/`](../../../utilities/ballast/README.md).  The 2026-11-05 matrix above is the historical
record (warm rows, 31 GiB ballast on the 93 GiB host).  Full details of the r666 follow-up and the owed-run audit
are in [`README.md`](README.md) and
[`benchmarks/2026-12-27-host-expert-coverage-cgroup.md`](../../../benchmarks/2026-12-27-host-expert-coverage-cgroup.md).

### r666 cgroup-rig runs (runs/cov-auto, cov-auto90b, cov-lme52)

On the 56 GiB cgroup rig the placement line now reports **55.7-55.9 GiB** (cgroup-aware) instead of the host's
~78 GiB:

| run | scope / knobs | placement available | budget | RESOLVED verdict |
|---|---|---|---|---|
| `cov-auto` | 56 GiB cgroup, default `MOE_HOST_LIMIT_FRAC=80` | 57 060.4 MiB = 55.7 GiB | 45 648.3 MiB (auto) | `COMPLEMENT 488/512 slots (95.3 %)`, fills buffered |
| `cov-auto90b` | 56 GiB cgroup, `MOE_HOST_LIMIT_FRAC=90` | 57 189.4 MiB = 55.8 GiB | 47 962.5 MiB (whole set) | `NEAR-MIRROR 510/512 slots (99.6 %)` (2 slots in the 1 024 MiB arena) |
| `cov-lme52` | 56 GiB cgroup, `-lme 52` | 57 191.2 MiB = 55.9 GiB | 53 248.0 MiB explicit | `MIRROR 512/512 slots (100.0 %)`, fills buffered |

`runs/cov-auto90` is also present (57 154.9 MiB available, 45 724.0 MiB = 80 % budget, `COMPLEMENT 489/512
(95.5 %)`): it follows the same default-80 % arithmetic as `cov-auto`, not the `MOE_HOST_LIMIT_FRAC=90` arm
(`cov-auto90b`).  Default `-lme auto` with `MOE_HOST_LIMIT_FRAC=80` still lands partial (44.6 GiB < 46.84 GiB set);
explicit `-lme 47` / `-lme 52` gives `MIRROR 512/512`, and `-lme 52` prints the set-size/coverage/mirror-value/
available guard WARN (recorded in `README.md` and the benchmark file).

**93 GiB control (2026-12-27, no cgroup, no ballast, placement/verdict only).**  Same launch shape (`llama-cli`,
Flash-Next GSQ-RCO-IQ3_S, 1 024 MiB arena, `MOE_EXPERT_HEATMAP=load`, `HIP_VISIBLE_DEVICES=0`,
`ROCBLAS_USE_HIPBLASLT=0`): placement available **81 994.4 MiB = 80.1 GiB**, default auto budget 47 962.5 MiB (whole
set), `MIRROR 512/512 slots (100.0 % coverage)`, fills buffered.  This is the emulation-arithmetic control, not a
new full performance row.

### Owed rows not measured

* **Explicit split-sweep arms** `(pool, arena) = (40, 26)` and `(34, 32)` of `archive/work/host-expert-split/`
  step 3 were not run: the campaign closed at r224 and the parity crossover already measured `(47, auto)`,
  `(44, auto)`, `auto` and `-lme 36`; a new explicit-arena sweep needs a decision (expensive 200k-context 56 GiB
  rig runs).
* **Cold-page-cache arm for the mirror row** was not run: expensive full rig row, and the tree/model/runner
  have moved since the 2026-11-05 warm matrix, so it needs a comparable methodology decision.

Closed/moot rows (the `-sm tensor` mirror row, the KV-pool 32k/64k high-hit rows, and the
`MOE_HOST_POOL_H2D`/`_ALLOC` rows) are audited with their reasons in [`README.md`](README.md).
