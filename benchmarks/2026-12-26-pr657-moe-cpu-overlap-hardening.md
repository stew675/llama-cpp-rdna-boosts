# PR #657 -- CPU-miss MoE pool hardening (r648 assessment, 2026-12-26)

**Submission:** https://github.com/stew675/llama-cpp-rdna-boosts/pull/657 (`@zhq445078388`, register; follow-up
to PR #645 on the opt-in `MOE_CPU_MISS_POOL` arm).  Cut against `v20-9c6a37dab-r646`, applied cleanly onto
r647; folded into blocks `0001` + `0012` + `0016`; default remains **OFF**.

## What the PR claims and what reproduced here

| claim | local evidence (Linux ROCm 10.2, gfx1201 unless noted) |
|---|---|
| unit suite + negative falsification | `test-moe-cpu-pool` 12/12 PASS, `--falsify` RC=1 (also compiler `clang++ 23.1.8`) |
| 3-arch compile gfx1201/gfx1100/gfx1151 | four touched TUs compiled for all three offload targets: rc 0, 0 warnings |
| auto-policy oracle (ABBA wall-step) | `MOE_CPU_MISS_POOL=auto` (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-ncmoe 40`, 1024 MiB arena): `cpu_bench=77.2 GB/s -> init pcie_frac=0.10`; ABBA `gpu=0.673 ms/pass` vs `cpu(frac=0.10)=0.580 ms/pass` (+16.1 %) -> `STEADY_ACTIVE`; 1764 batches / 7308 jobs; 0 timeouts/overflows |
| true GPU fallback 0-ULP on timeout/invalid/overflow | 64-token greedy shape, `MOE_CPU_MISS_POOL_PCIE_FRAC=0.2`: `timeout` (`status=6`), `invalid` (`status=1`), `overflow` (`status=4`) all exit 0, log `gpu_fallbacks=1`, and read the OFF hash `0c2291183d46` (757 chars); 0 faults |
| host-pool eviction fencing / per-stream / graph invalidation | `gate-host-pool.sh` 56/56 PASS; `gate-moe-devremap-partial.sh` PASS (`16c01822b96f`); gate 87 default/off hash unchanged `e378db26a5fb` |
| default OFF inertness | gate 87 default and `=0` arms print no `moe_cpu_pool:` census, read one hash; `MOE_CPU_MISS_POOL=auto` is the opt-in arm |

Full gate 87 with the new arms: default/off silent + `e378db26a5fb`; opt-in explicit `0.2` armed; auto-oracle
armed with `cpu_bench`; three fault-injection arms `status=6/1/4` + `gpu_fallbacks>0` + off hash; GPU journal
clean.  `validate-set.sh` PASS on tree `508e9488310edcfae0b9c97e51d5e534a04b7bef` (strict 21/21, closure 9 within
ratchet 32, block syntax 74 within 76, rung 0 unexplained, hub churn 0, credit 0 debt); `check-offline-tests.sh` PASS, `check-shlib-symbols.sh` 16/16, `check-gen-docs.sh` PASS, `gate-moe-promise.sh` PASS (120/120 repaired, `c16ca3874bc2`), `gate-moe-residency-repro.sh --quick` PASS (acceptance 0.68836), `gate-mwr-exact.sh` PASS (`175fec3fe943`), canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**, coherence 4B `7e6229b260f6` (1 GPU and 3-GPU tensor).  Cross-arch: gfx1100 (`fingon`) whole-set `all` build rc 0 + gate 87 PASS (default/off `0cc705e2ff62`, opt-in explicit share armed, auto-oracle armed, timeout/invalid/overflow 0-ULP to off, GPU journal clean); gfx1151 (`halo`) whole-set `all` build rc 0, unit 12/12 + falsify, 4B coherence `7e6229b260f6`, `MOE_CPU_MISS_POOL=auto` on a 35B MoE dormant (APU/GTT, no census).

## Not validated here (remains the contributor's or the campaign's)

- Windows 11 / 2x R9700 real-silicon arms reported by the contributor: 32K `q8_0` coherence, `IQ3_S` MTP
  acceptance parity, `llama-server -np 4`, 2x `-sm layer` / `-sm tensor` matrix, MSVC host tests.
- Linux 128K long-context coherence, two-slot acceptance purity, the full `-sm layer`/`-sm tensor` acceptance
  matrix, and prefill-side role.  These stay open in `wip/moe-cpu-overlap/README.md` and block nothing in the
  opt-in, default-OFF delivery.

## Assessment

Sound, well-scoped hardening with honest default-OFF status and reproducible claims.  Accepted and folded into
blocks `0001`/`0012`/`0016`; no new block; closure held at 9 (renamed test local `stood_down` -> `hit_standdown`);
gate 87 covers the new auto/fault behaviour.  The PR's own Windows arms stay attributed to the contributor.
