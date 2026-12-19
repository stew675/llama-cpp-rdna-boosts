# wip/moe-cache-layer-sizing-and-decode-dedup-r572

> **Status: DRAFT -- user review pending; NOT submitted.**
> **Rebased onto `v20-6a72ead81-r583` (`origin/main` `57e87b2e`; delivery tip `a6cfdf590`, tree `e8b1862381ebce8365e5ed7c783f55545df4c259`).**  `0001` + `0002` were regenerated (hunk line numbers only; every `+`/`-` and context line is byte-identical) and apply standalone on clean `r583` with `git apply --check --whitespace=error`, 0 offsets / 0 fuzz.  The silicon numbers below were measured on `r571` and were not re-run on `r583`.
> **The former addendum `0003`** (`devremap_prep_locked` lag-replay dedup plus the pointer+length `moe_cache_dedup_ids` overload) **moved unchanged to `#584`** (`wip/moe-submirror-decode-dedup-synergy-r578`, now its patch `0001`).  Its `.cu` hunk overlapped `#579`'s adjacent `t.fill_failed ||` hunk in `devremap_prep_locked`, so `#573` and `#579` could not co-apply in either order.  After the move, `#573` and `#579` are independent (each applies standalone on `r583`, and they co-apply in either order), and `#584` carries both dedup wirings on top of `#573 + #579`.
> Verified on Windows 11 WDDM (`r571` build/GPU verification; rebased onto `r572` with zero diff in
> `moe-expert-cache.cu`, AMD Adrenalin 26.12.1, 2x R9700).  Linux ROCm 10.2 delivery gates:
> **not run (no Linux host)**.

L1 VRAM arena per-layer slot sizing by marginal routed mass per byte (`MOE_EXPERT_CACHE_SIZING`), decode/MTP
cross-token routing-id dedup (`MOE_EXPERT_CACHE_DEDUP`), and -- as a separately revertible second patch -- Windows
persistence of the MoE expert heat map (`MOE_EXPERT_HEATMAP_WIN32`) together with a Windows-only default change of
`MOE_EXPERT_SEED` from `eager` to `lazy` (`_WIN32` only; Linux/POSIX default `eager` is 100% untouched).

## Important Windows Default Change in Patch 0002 (`MOE_EXPERT_SEED`: `eager` -> `lazy` on `_WIN32`)

**Patch 0002 changes the default of `MOE_EXPERT_SEED` from `eager` to `lazy` on Windows (`_WIN32` only; Linux/POSIX
default `eager` is 100% untouched).**

### Measured reason (5-arm MTP-PP ablation, 1x R9700 IQ3_S, Adrenalin 26.12.1, frozen prior `1f4256a7`)

When Patch 0002 first enabled heat-map loading on Windows with the upstream `MOE_EXPERT_SEED=eager` default, 1x R9700
MTP-mode prefill dropped from `~110-118 t/s` to `~85 t/s` and server startup stretched from `~15s` to `~39s`.  A
5-arm ablation proved that eager startup heat-seeding (`apply_heat_seed_locked`, 144 tables) and host-pool complement
reranking (`pool_rerank_from_heat_locked`, 285-288 pools) -- not Patch 0001 and not `MOE_HOST_POOL_SINK` demotions --
caused the entire clamp by inflating prefill `arena_copies` by `+46.8 GiB` (`139.6 -> 186.4 GiB`):

| Arm | Config | Startup load (s) | Seed / rerank lines | Prefill `arena_copies` (GiB) | MTP-PP (t/s) | MTP-TG (t/s) | Text / accepts |
|---|---|---:|---:|---:|---:|---:|---|
| **A** | `base` (no prior) | 15.1 | 0 / 0 | 135.8 | 110.1 | 31.6 | ref |
| **B** | `0001 + 0002`, `MOE_EXPERT_SEED=eager` | 38.7 | 144 / 285 | 186.4 | 84.9 | 38.2 | bit-exact |
| **D** | `0001 + 0002`, `eager`, `MOE_HOST_POOL_SINK=0` | 36.7 | 144 / -- | 186.4 | 80.1 | 35.2 | bit-exact |
| **E** | `0001` off (`SIZING=0 DEDUP=0`) + prior (`eager`) | 31.1 | 144 / 288 | 186.2 | 84.8 | 35.2 | bit-exact |
| **C** | **`0001 + 0002`, `MOE_EXPERT_SEED=lazy`** | **11.0** | **0 / 0** | **139.6** | **114.5** | **37.3** | **bit-exact** |

- In the No-MTP follow-up (`B` vs `C`), `lazy` also improved No-MTP PP by **+7.9%** (`98.8 -> 106.5 t/s`) and cut
  startup from `27.1s` to `11.1s` while keeping `SIZING applied=1` and bit-exact outputs.
- **Override / maintainer preference**: Explicit `MOE_EXPERT_SEED=eager` (or `1`) still restores eager seeding on
  Windows, and `MOE_EXPERT_SEED=auto` / `lazy` / `0` work identically.  If you prefer keeping `eager` as the Windows
  default as well, we are happy to revert that hunk.

## Summary

- **Packaging branch base**: `v20-c4b6890f8-r572` (`origin/main` `263197e3`, release commit `4c95c511`, base
  llama.cpp `c4b6890f8`, delivery tree `75d32cb512c6d5f911be12393eb900d9e73578d0`, fork tip `e1115a4b2`).
- **Build & GPU verification base**: `v20-c4b6890f8-r571` (`e37e7034`, release commit `f5721a2b`, delivery tree
  `312ccaf052aca3db9f02d2196ac2926846e019f1`, fork tip `1d1f91b7e`).  `r571 -> r572` did not touch
  `ggml/src/ggml-cuda/moe-expert-cache.cu` (zero diff), and `git apply --check --whitespace=error` passes on both
  `r571` and `r572` trees.
- **Target fold blocks** (both patches touch only `ggml/src/ggml-cuda/moe-expert-cache.cu`, plus the new header
  `ggml/src/ggml-cuda/moe-expert-cache-plan.h` from 0001 -- pure C++17, no CUDA/HIP includes, 0 `HUB_HEADERS` touched):
  - `patches/0008-rdna-boosts-block-0008-the-expert-cache-engine-slab.patch` -- primary: introduces the heat map
    (`heat_map_save_locked`/`heat_map_open_locked`), `MOE_EXPERT_SEED` parsing (all of 0002), `settle_decide_locked`,
    and `moe_cache_update_host` (0001's dedup and demand-gate hunks).
  - 0001's sizing hunks sit in `alloc_all_locked` (introduced by block `0001`) and `moe_cache_rearm` (block `0000`);
    folding them into 0008 with the rest is the natural cut, the maintainer's ladder decides.
- **Patches** (`git format-patch --no-signature`, LF-only, ASCII-only, no BOM):
  - `0001-ggml-cuda-add-L1-marginal-mass-layer-sizing-and-deco.patch` -- DEDUP + SIZING planner, with a shadow
    `SIZING=0` state machine that keeps every table's identity/fusion state equal to `SIZING=0` (2 files,
    `+1032/-7`).  SHA-256 `4a2afa70e50ab538f463bab0c74d4bd3aeee9346003e926e49db51825d5b1e3d`.
  - `0002-ggml-cuda-persist-the-MoE-expert-heat-map-on-Windows.patch` -- Win32 heat-map save/load + Windows-only
    `MOE_EXPERT_SEED=lazy` default (1 file, `+111/-32`).  SHA-256
    `220dbd346d050ba6d3eacb5701055b2cff813077ffe98b77851f629c06d0b633`.
- **Environment variables** (all `MOE_`-prefixed, covered by the KV-compat runtime-env namespace scan; registered in
  `DIAGNOSTIC.md` section 1.2, with notes on `MOE_EXPERT_CACHE_SLOTS`, `MOE_EXPERT_HEATMAP_DIR`, and the Windows
  `MOE_EXPERT_SEED=lazy` default in `ENVIRONMENT.md` section 1.2): `MOE_EXPERT_CACHE_SIZING` (default 1),
  `MOE_EXPERT_CACHE_DEDUP` (default 1), `MOE_EXPERT_HEATMAP_WIN32` (default 1).  `0` restores the previous behaviour in
  each case.

## Why patch 0002 exists

The heat-map sidecar (block 09, r60) is a Linux design: staged `tmp` + `fsync` + `rename`.  On Windows the whole
save, the (portable) load and the path resolver were fenced off with `#if !defined(_WIN32)`, and the resolver's Windows
branch set `g_heat_write_ok = false`.  So on Windows no decode prior ever existed, the alloc-time planner of 0001 had
nothing to rank (`applied=0`), and 0001 alone was DEDUP-only there.  0002 adds a Win32 branch following the file's
existing helper pattern (`CreateFileA` -> `WriteFile` -> `FlushFileBuffers` ->
`MoveFileExA(MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)`, `GetFileAttributesA` for the read-only freeze); the
POSIX branch is the previous code moved into a helper.  0002 also sets the Windows-only default `MOE_EXPERT_SEED=lazy`
for the ablation reason documented above.  The steady-sizing re-arm still needs the movable-boundary slab (Windows HIP
default off) and is not changed.

## Upstream delta `r567 -> r571 -> r572`

- `r568..r572` did not modify `ggml/src/ggml-cuda/moe-expert-cache.cu` (zero diff across `r567..r572`).  Both patches
  apply cleanly onto both `r571` (tree `312ccaf052`) and `r572` (tree `75d32cb512`) with zero conflicts and zero
  semantic drift.
- Full clean Windows rebuild, 3-arch HIP compile, `test-backend-ops`, default/override smoke checks, identity
  (+/- MTP), prefill KLD, and 6-rep order-balanced ABBA benchmarks were all re-run directly on **r571** on **AMD
  Adrenalin 26.12.1**.

## Verification

Platform: Windows 11 (build 26300) WDDM, **AMD Software: Adrenalin Edition 26.12.1** (`DriverVersion 32.0.32031.5009`,
`26.20.31.05-261209a-206916C-AMD-Software-Adrenalin-Edition`, 2026-12-13), System32 `amdhip64_6.dll` `10.0.3653.0` /
`amdhip64_7.dll` `10.0.3686.0`, TheRock ROCm SDK 10.0.0 (`amdhip64_7.dll` `10.0.3581.0`, HIP runtime `7.15.26333`),
2x AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB), Core Ultra 7 270K Plus, 64 GB RAM.  Model: Qwen3.8-Flash-Next GSQ-RCO
IQ3_S on 1x R9700 with all experts host-resident (`-cmoe -lme auto`, `-c 32768 -ctk/-ctv q8_0 -fa on -b/-ub 2048`).

| Gate / check | Base | Result |
|---|---|---|
| `git apply --check --whitespace=error` | r571, r572 | **PASS**: 0001 alone, 0002 alone, and 0001 + 0002 on both `r571` (`312ccaf052`) and `r572` (`75d32cb512`) |
| Patch hygiene | r572 | **PASS**: LF-only, no BOM, ASCII-only added lines, `--no-signature`, `git diff --check` clean |
| `scripts/check-windows-portability.sh --diff-from <r571>` | r571 | **PASS** (2 files, no unguarded POSIX call/type) |
| `scripts/check-hub-header-churn.py` | r572 | **PASS** (0 of 10 `HUB_HEADERS` touched; `--self-test` OK) |
| Windows HIP full Release build/link (`-DLLAMA_BUILD_TESTS=ON`, all targets) | r571 | **PASS** (`737/737` clean base + PR-1 incremental; `moe-expert-cache.cu` warnings `22 -> 16`, 0 new warnings) |
| 3-arch HIP compile (`gfx1201`/`gfx1100`/`gfx1151`) | r571 | **PASS** (`3/3 RC=0`) |
| `test-backend-ops -o MUL_MAT_ID` | r571 | **PASS**: `1617/1617` on `ROCm0`, `1617/1617` on `ROCm1` (Adrenalin 26.12.1) |
| CPU unit/property tests of the planner (14 tests, 2,400 random transitions vs an independent `SIZING=0` model) | r565 | **14/14 PASS** |
| Smoke: default (`MOE_EXPERT_HEATMAP=load`, no `MOE_EXPERT_SEED`) | r571 | **PASS**: `load=12.1s`, `SIZING applied=1` (`192/243/385`), `0` eager seed / `0` rerank lines (`144` arena + `144` pools deferred) |
| Smoke: explicit `MOE_EXPERT_SEED=eager` override | r571 | **PASS**: `load=38.3s`, `SIZING applied=1`, `144` eager seed / `285` rerank lines, `0` deferred |
| Smoke: explicit `MOE_EXPERT_HEATMAP_WIN32=0` kill switch | r571 | **PASS**: `load=11.1s`, `applied=0`, `0` heat-map loads/saves (prior `1f4256a7` verified unchanged across all runs) |
| Greedy text + every top-20 logprob, 3 requests (3,170 / 49 / 3,170 tokens), `base` vs `full` vs `prior_off` | r571 | **bit-exact** (`meanKLD=0.000000`, `maxKLD=0.000000`, `top1=100.000%`, `probs_bitexact=True`) |
| Same with MTP (`draft-mtp`, n_max 4), `base` vs `full` | r571 | **bit-exact** (`meanKLD=0.000000`, `maxKLD=0.000000`, `top1=100.000%`, `probs_bitexact=True`) |
| Prefill-logit KLD (`llama-perplexity --kl-divergence`, 4 x 2048) | r571 | **mean 0.000000, same-top 100.000 %**; max 0.000050 equals the base-vs-base control (`PPL=7.6197`) |
| Linux ROCm 10.2 delivery gates (`scripts/gate-prefill-logits.sh` etc.) | -- | **not run (no Linux host)** |

### Speed, 1x R9700 IQ3_S (r571, Adrenalin 26.12.1; 6 order-balanced ABBA reps = 2 rounds x 3; ~6.33k-token prompts, 256 new tokens; mean, sd, [min-max])

No `MOE_EXPERT_SEED` env var set on either arm (PR-1 uses the new Windows default `lazy`; `MOE_EXPERT_HEATMAP=load` pins the frozen prior `1f4256a7`).

| arm | Load (s) | No-MTP TG t/s | MTP TG t/s | No-MTP PP t/s | MTP-mode PP t/s |
|---|---|---|---|---|---|
| `base` (`r571`) | 14.6 / 15.1 | 28.43 sd 1.82 `[26.11-30.17]` | 34.14 sd 1.95 `[31.71-36.08]` | 99.77 sd 7.81 `[89.46-106.72]` | 104.59 sd 15.69 `[85.93-123.11]` |
| **`0001 + 0002` (default)** | **9.6 / 10.6** | **29.04** sd 2.15 `[26.14-30.83]` | **39.06** sd 2.05 `[36.31-41.27]` | **109.62** sd 11.88 `[94.11-120.77]` | **112.80** sd 20.66 `[90.09-135.45]` |
| **paired delta** | **-34% / -30%** | **+2.12%** `[-0.94..+6.93%]` (5/6+) | **+14.50%** `[+8.92..+19.57%]` (6/6+) | **+9.70%** `[+3.98..+15.29%]` (6/6+) | **+7.43%** `[+2.53..+13.11%]` (6/6+) |

- Paired per rep (same prompt, identical output SHA `4a07c0a1bce773ce` / `9ec344ecd3db93da` / `7b85620ea9afaa80` and
  identical MTP draft acceptance `890/1480` across all 6 reps):
  - **No-MTP TG**: **+2.12%** (`R1: 28.37 -> 29.09`, `R2: 28.49 -> 28.99`), **No-MTP PP**: **+9.70%** (`R1: 100.54 -> 108.61`, `R2: 99.01 -> 110.62`, 6/6+).
  - **MTP TG**: **+14.50%** (`R1: 34.01 -> 39.32`, `R2: 34.26 -> 38.80`, 6/6+), **MTP PP**: **+7.43%** (`R1: 91.35 -> 94.56`, `R2: 117.82 -> 131.04`, 6/6+).
  - **Startup load time**: No-MTP `14.6s -> 9.6s` (`-34%`), MTP `15.1s -> 10.6s` (`-30%`; vs `38.7s` with `eager` seed).
  - **Expert H2D traffic (3-request cold-start identity workload, 0 GiB startup seed)**:
    - No-MTP: `base` `31.06 GiB` (`31,806.6 MiB`, 91.46% hit) -> `prior_off` `30.97 GiB` (91.48% hit) -> **`full` `29.11 GiB`** (`29,812.1 MiB`, **-6.3%** total H2D, cold-reads `-29.1%`, 91.96% hit, `applied=1`, `192/265/399`).
    - MTP: `base` `38.24 GiB` (`39,159.0 MiB`, 92.51% hit) -> **`full` `35.57 GiB`** (`36,421.3 MiB`, **-7.0%** total H2D, cold-reads `-12.8%`, dedup `802,140 -> 522,456` / `34.9%` skipped, `applied=1`, `192/243/385`).

### Non-regression (r565, 0001, Adrenalin 26.9.2)

| config | base TG | 0001 TG | base PP | 0001 PP | text |
|---|---|---|---|---|---|
| 2x R9700 IQ3_S in VRAM, `-sm layer` (3 reps) | 63.60 `[63.33-64.09]` | 63.39 `[63.18-63.71]` | 2588.7 | 2602.5 | identical per rep |
| 2x R9700 Flash-Next Q4_K_M overflow, `-sm layer` (3 reps) | 16.28 `[8.04-22.09]` | 16.44 `[8.17-22.37]` | 66.8 | 67.2 | identical per rep |

On 2x Q4_K_M with host-resident experts (`-sm layer` and `-sm tensor`) the base itself does not give one greedy text
run-to-run: a short prompt after a long one lands in one of two outputs depending on the expert-cache trajectory
(the residency-as-input effect of `GREEDY-PURITY.md` section 89).  Every output observed with 0001 was also observed
with the unmodified base, and runs on the same trajectory are bit-identical; a single base-vs-patch comparison cannot
certify identity on that shape, so none is claimed here.
