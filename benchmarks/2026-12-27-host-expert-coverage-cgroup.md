# 2026-12-27 — host-expert coverage: cgroup-aware loader figure, visible verdict, `/props`, `-lme` guard (r666)

**`WORKLOG.md` 261227.017**, `wip/host-expert-coverage/` archived to `archive/work/host-expert-coverage/`.

The three `host-expert-coverage` remaining items were closed in blocks `0016` + `0019`: the loader's
`host_experts_available_bytes()` and the pool's `pool_available_ram_bytes()` now take
`min(MemAvailable, cgroup v2 memory.max - memory.current)` walking up unlimited ancestors (no-cgroup and
Windows unchanged); the RESOLVED pool WARN is the operator-visible verdict line (`MIRROR` / `NEAR-MIRROR` /
`COMPLEMENT` + coverage + `fills: buffered (...)` / `O_DIRECT`, with `NONE` when no pool was built) and the
same verdict is exposed in `GET /props` as `host_experts`; and an explicit `-lme N` emits a loader WARN
naming the host-expert set size, the byte coverage `N` would buy, the smaller `N` that would cover the whole
set, and the available memory.

## 56 GiB cgroup rig (`archive/work/bench-56gb/run.sh`, model Flash-Next GSQ-RCO-IQ3_S, 47 962.5 MiB host set)

Launch: `llama-cli -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --fit off -ngl all --n-cpu-moe 48
--limit-host-experts auto --load-mode mmap --lazy-mode on -c 4096 -fa on -ctk q8_0 -ctv q8_0 -b 512 -ub 512
--spec-type none -n 1 -lv 4`, inside `archive/work/bench-56gb/run.sh`'s `MemoryMax=56G MemorySwapMax=0` scope,
`MOE_EXPERT_CACHE_MIB=1024` (a small arena to imitate the rig's `-c 204800` shape), `MOE_EXPERT_HEATMAP=load`,
`ROCBLAS_USE_HIPBLASLT=0`, `HIP_VISIBLE_DEVICES=0`.  Host `/proc/meminfo` `MemAvailable` at the same moment
read ~78 GiB.

| run | scope / knobs | placement available | budget | RESOLVED verdict |
|---|---|---|---|---|
| `cov-auto` (`runs/cov-auto/server.log`) | 56 GiB cgroup, default `MOE_HOST_LIMIT_FRAC=80` | **57 060.4 MiB = 55.7 GiB** | 45 648.3 MiB (auto resolution) | `COMPLEMENT 488/512 slots (95.3 % coverage)`, `fills: buffered (page cache as L3)` |
| `cov-auto90b` (`runs/cov-auto90b/server.log`) | 56 GiB cgroup, `MOE_HOST_LIMIT_FRAC=90` | **57 189.4 MiB = 55.8 GiB** | 47 962.5 MiB (whole set) | `NEAR-MIRROR 510/512 slots (99.6 % coverage)` with the 1 024 MiB arena holding 2 slots; the budget covered the set |
| `cov-lme52` (`runs/cov-lme52/server.log`) | 56 GiB cgroup, `-lme 52` | **57 191.2 MiB = 55.9 GiB** | 53 248.0 MiB explicit | `MIRROR 512/512 slots (100.0 % coverage)`, `fills: buffered (page cache as L3)` |

`cov-lme52`'s loader WARN (the guard's acceptance, printed at WARN without `-lv 4` in the server's threshold):

```
host expert budget: -lme 52 (52.0 GiB) against a host expert set of 47962.5 MiB (46.84 GiB): would cover
100.0 % of the set (the whole set); -lme 47 (47.0 GiB) would cover the whole set (a MIRROR).  Available
memory: 57191.2 MiB (55.9 GiB).
```

**Arithmetic finding (do not quote the campaign's "auto mirrors on the 56 GiB rig" without this).**
`MOE_HOST_LIMIT_FRAC` defaults to 80, and 80 % of 55.8 GiB is 44.6 GiB < the 46.84 GiB host-expert set, so
`-lme auto` with the shipped default cannot produce a mirror on a 56 GiB cgroup — it lands at 95.3 % (the
same partial band the campaign was opened on, now driven by the real container figure instead of the host's
78 GiB).  A mirror needs `MOE_HOST_LIMIT_FRAC >= 86` (90 covered the set in `cov-auto90b`, where the
overflow-only planner left 2 slots in the 1 024 MiB arena and reported `NEAR-MIRROR 510/512`) or an explicit
`-lme 47` / `-lme mirror`.  This is a property of the 80 % default against a 46.84 GiB set, not of the
cgroup walk: the walk itself reports 55.7-55.9 GiB instead of the host's ~78 GiB.

## Server `/props` field

`llama-server` on the same build with the IQ4_NL Flash-Next host set (`-ncmoe 48 --limit-host-experts 8`,
8 192 MiB pool) returned, before and after a completion:

```json
"host_experts": {
  "state": "COMPLEMENT",
  "slots": 62,
  "n_experts": 512,
  "coverage_pct": 12.109375,
  "fill_mode": "buffered (page cache as L3)",
  "verdict": "COMPLEMENT 62/512 (12.1 %) fills: buffered (page cache as L3)"
}
```

The CLI WARN line for the same run reads
`host pool layout (RESOLVED, first table): COMPLEMENT 62/512 slots (12.1 % coverage) -> ...; fills: buffered
(page cache as L3).`

## Gates

* `scripts/validate-set.sh` PASS (strict 21/21, tree `576beb2e6702cc0319e239996ce0a6bc8eeb6e52`, derived tip
  `fc82bdb10`, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0
  new, hub churn 1 code header `ggml-backend.h` 34 tokens, credit 0 debt, numeric register 63 rows).
* `scripts/gate-host-pool.sh` **64/64** (adds `visible` at `-lv 2`, checks the WARN verdict/state/coverage/fill
  mode, `dio` fill mode `O_DIRECT`, and `pin0` `NONE`; one greedy hash `83d058e8af9c`, KLD mixture 0.000000 /
  100.000 %, GPU journal clean).
* `scripts/gate-host-read-transport.sh` **33/33** (verdict fill mode on `refc` / `filec` / `dioc`; same
  transports, text `bcff534f778e`, mlock arms and quantities unchanged).
* `scripts/check-shlib-symbols.sh` 16/16; whole-set `all` build rc 0 on gfx1201/ROCm 10.2.
* `MOE_HOST_POOL_PIN=0` arm: `host pool layout (RESOLVED): NONE 0/0 slots (0.0 % coverage) -- no host pool was
  built; fills: buffered (page cache as L3)`.
