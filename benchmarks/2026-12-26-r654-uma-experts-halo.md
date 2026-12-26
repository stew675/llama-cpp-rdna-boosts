# r654 -- UMA GTT expert-store gate validation on gfx1151 APU (TODO #499)

Date: 2026-12-26.  Release `v20-9c6a37dab-r654`, tree
`0141444df7d464456b47c98cbd132e0107782031`, derived tip `e5ee0d7c2`.  No delivery code changed.

## Purpose

HOP-10 `38eff1303` skips startup mmap prefetch when MoE routed experts are host-resident
(`has_host_exps` over host-buffer `exps.weight` tensors in `src/llama-model.cpp`).  On the local
discrete gfx1201 box the applicable gates passed (`gate-host-pool.sh` 60/60,
`gate-host-read-transport.sh` 30/30), but `gate-uma-experts.sh` is the APU GTT-store gate and its
discrete host pool is unreachable.  This record closes TODO #499 with the full gate on `halo`
(gfx1151 APU) at the final r654 tree.

## Environment

- Box `halo`: Ryzen AI MAX+ 395 / Radeon 8060S, gfx1151 APU, 123 GiB RAM, Linux
  `7.3.11-300.fc45.x86_64`, `amdgpu.gttsize=124000 ttm.pages_limit=31744000
  transparent_hugepage=madvise`.
- ROCm line resolved from the build's RUNPATH: `/opt/rocm-10.2.0-gfx1151/lib`.
- Binary: `~/llama.cpp/build-rocm/bin/llama-cli`, `version: 1.2.0-dev (build 13723, commit
  e5ee0d7c2)`, git tree `0141444df7d464456b47c98cbd132e0107782031`.
- Gate scripts synced from the r654 delivery repo (`scripts/gate-uma-experts.sh` sha256
  `8ce96d4eaa7ede4bf16e08c6c2be1c029e4ac21489821be142a5cfdbe2947228`).

## Run

`MODEL` and `MODEL_RAM` were the gate defaults.  The default `MODEL_LAZY` (Qwen4-35B-A3B UD-IQ4_NL)
is absent on `halo`, so it was pointed at the available Qwen4-35B-A3B UD-Q4_K_M shard 1 (its shard 2
carries the 10 986.6 MiB on-demand PLE table).  The full gate was run (no `--quick`, no `--no-ram`,
`--keep` to preserve per-arm logs):

```
LLAMA_CLI=$HOME/llama.cpp/build-rocm/bin/llama-cli \
MODEL_LAZY=/llm/models/Qwen4/35B-A3B/Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
KEEPOUT=$HOME/uma-gate-r654-keeepout \
./scripts/gate-uma-experts.sh --keep
```

Result: **66 checks, 0 failures** (`exit 0`), log sha256
`dc909e07bb26e13ab804532b093ce7710412a5ee325d0476c125ffd8a7e13a96`.

Key readings:

- Every main arm's greedy text is `575 chars sha=4f29f1e4a4d6` (`off`, `ref`, `mapwarn`,
  `bufferedwarn`, `resident`, `budget`, `lmeauto`, `lock`, `pfoff`, `pfcp`, `inplace`, `shapefit`,
  `cold`, `fault`, `nohb`, `touch1/2/3`, `pfverify`); the >RAM `ram` arm completes with
  `570 chars sha=4cc5ad1b40a4`; the lazy arms agree on `609 chars sha=66920ee6607b`.
- Arena is non-vacuous: `120 table(s) resident`, `6323 eviction(s)`, `0 arena releases`,
  `extent budget 4096.0 MiB for a 18662.5 MiB expert set`.
- Budget arms: `budget` extent `6144.0 MiB` for `-lme 6`; `resident` (`-lme 20`) and `lmeauto`
  both read `0 evictions`; `lock` clamps under the 1 GiB memlock barrier.
- Fit arithmetic (issue #435): `lazyon` `21991.2 MiB` resident + `10986.6 MiB` on demand ==
  `lazyoff` `32977.8 MiB`; the on-demand table is the PLE shard.
- Device-pool ceiling arms (issue #439): all four `devpool*` arms plus `devpoollme` behave as
  specified under the 10737 MiB / 1024 MiB faked ceilings.
- Fault and streaming arms: `fault` `234 prefill fill(s) declined`; `pfcp` `12381.4 MiB` read of
  `17575.1 MiB` used over `11300` coalesced spans; `pfoff` `13760.3 MiB` per-expert; `inplace`
  `207` table calls / `287` slot admissions / arena D2D `1871.8 MiB` vs `pfcp` `5195.7 MiB`;
  `pfverify` no mismatch; no demand fill waited `>= 1 ms`; `touch1/2/3` identical.
- `shapefit` takes the arena at `-lme 4`; `resident` placement at `-lme 20`; `ram` gets the auto
  arena with the env unset; `nolme` is refused with the actionable `-lme` message.
- No arm logged a GPU fault, abort or assert.  The gate's in-script prefill-logit KLD call was not
  requested for this validation (`--kld` omitted); the r654 release already carries the canonical
  prefill-logit evidence on this tree.

No interaction with the HOP-10 prefetch skip was found and no delivery change was needed.  Gate
evidence was recorded on tree `0141444df7d464456b47c98cbd132e0107782031` with
`scripts/gate-evidence.sh` (`gate-uma-experts`, PASS, box `halo`).
