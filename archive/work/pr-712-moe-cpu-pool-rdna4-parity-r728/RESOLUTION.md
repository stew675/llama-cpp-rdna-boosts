# PR #712 resolution -- RDNA4 CPU-miss pool exact parity and route isolation (r728)

**Outcome:** accepted and integrated into existing blocks `0001` and `0016` as an **opt-in improvement,
default `MOE_CPU_MISS_POOL=0` unchanged**.  No block was added, renumbered or retired; no environment
variable, CLI option, `#define`, hub header, `TODO` or numeric-register row was added.  The maintainer's
decision (2027-01-01) is to keep the feature opt-in default OFF while the submitter's follow-up PRs cover
the remaining parity gaps; `gfx1200` stays in the concrete allowlist (sibling Navi 44 target, allowlisted
by the same wave32 kernels but not validated on silicon here).

## What shipped

- **Block `0001`** (`ggml/src/ggml-cuda/moe-cpu-pool-{plan,kernels}.h`, `moe-cpu-pool.{h,cu}`,
  `tests/test-moe-cpu-pool.cpp`, plus new `moe-cpu-pool-q4k-rdna4.h` and `moe-cpu-pool-iq-rdna4.h`):
  - RDNA4 (concrete `gfx1200`/`gfx1201`, wave32, matching build flags) exact CPU/GPU parity for the
    pool's `Q4_K` (VDR4), `IQ3_S` and `IQ2_S` (VDR2) kernels, scalar and AVX2+FMA, matching the GPU's
    VDR/4-group K accumulation and 16->8->4->2->1 butterfly reduction bit for bit.
  - Multi-wave fail-closed GPU GLU handoff: doorbell page grows from 57984 B to **65152 B**
    (`< 64 KiB`), `out_buf` 9984 floats; raw `[up, gate]` dots are activated on the GPU by
    `wait_acc_kernel`'s native `ggml_cuda_op_glu_single`, and a shape that cannot be waved fails closed
    (`max_jobs == 0` / host validation rejected) instead of silently falling back to CPU `std::exp`.
  - Route-scoped legacy capacity isolation: `MOE_CPU_POOL_LEGACY_OUT_BUF_FLOATS = 8192` applies to every
    non-`RDNA4_V1` route (`gfx12-generic`, `gfx1100`, `gfx1151`, CUDA, unsupported quants) in all three
    layers (planner in `moe-expert-cache.cu`, publisher + `publish_kernel`, host validation); only
    `RDNA4_V1` uses 9984.  `moe_cpu_pool_device_coop_route(device, wtype)` is exported for the planner.
  - Concrete `gcnArchName` guard (`gfx1200`/`gfx1201` with optional `:...` suffix) rejecting
    `gfx12-generic` (which shares `cc=0x1001200`); bench cache key is per route/order/AVX2.
- **Block `0016`** (`ggml/src/ggml-cuda/moe-expert-cache.cu`): the CPU-pool table planner passes the
  per-device cooperative route flag into `moe_cpu_pool_max_jobs_for_shape`.
- The submitters's `wip/moe-cpu-pool-rdna4-parity-r722/0001-...patch` and `README.md` are archived here;
  internal round-name/PR-number comments were cleaned on fold (`r728` block notes).  The contributor's
  Windows 11 / 2x R9700 arms remain theirs.

## Verified claims (gfx1201 / ROCm 10.2 unless named)

- Patch hygiene: SHA-256 `5d41d3ecdf1cb1cbd1407ea5f344014983bd3174b211ea57e7cf027d0e509836`,
  8 files +2163/-154; applies cleanly with `git apply --whitespace=error` on the r727 tree (including
  PR #711's changes).
- `tests/test-moe-cpu-pool.cpp`: default PASS on gfx1201/gfx1100/gfx1151; all six negative modes
  (`--falsify`, `--falsify-q4k-order`, `--falsify-iq-order`, `--falsify-route`, `--falsify-glu-fallback`,
  `--falsify-generic-cap`) exit RC=1 on all three; scalar build PASS.
- Whole-set `all` build rc 0 on all three arches (gfx1201 `soar`, gfx1100 `fingon`, gfx1151 `halo`).
- Gate 87 `gate-moe-cpu-pool.sh`: PASS on gfx1201 (default/off silent and hash-equal; opt-in/auto/fault
  arms armed, `gpu_timeouts=0 gpu_overflows=0`; its 32-token opt-in text now matches the OFF hash
  `e378db26a5fb`).
- Live RDNA4 parity with the pool confirmed active (`-lv 4` census):
  - `Qwen4-35B-A3B Q4_K_M` (all 120 expert tensors Q4_K): 128- and 256-token greedy hashes identical
    OFF vs ON; `-ub 8` KLD `0.000002 ± 0.000001` / 100.000 % same-top-p, equal to the OFF-vs-OFF
    self-comparison floor.
  - `Qwen4-35B-A3B-IQ3_S` (all 123 expert tensors IQ3_S): 256-token greedy hash identical; `-ub 8` KLD
    `-0.000001 ± 0.000001` / 100.000 %; 2-device `-sm tensor` 128-token hash identical with both devices
    armed.
  - `Qwen3.8-Flash-Next IQ3_S` (IQ3_S/IQ2_S gate+up tables delegated, the IQ4_NL/Q2_0/IQ3_XXS tables
    unsupported and left on GPU): 128-token greedy hash identical; `-ub 8` KLD `0.000000 ± 0.000001` /
    100.000 % -- real-silicon parity for IQ2_S as well as IQ3_S.

## Remaining parity gaps (recorded, not claimed fixed)

- `Q6_K` and `Q8_0` still take the original CPU kernels: `Qwen3.6-35B-A3B UD-Q6_K` with the pool active
  reads mean KLD **0.001158 / 96.825 %**; `Qwen3.6-35B-A3B UD-Q4_K_M` reads **0.000161 / 99.206 %**
  because its 3 `Q6_K` down tables are delegated (Q5_K is unsupported).
- `gfx1100` and `gfx1151` stay on the generic (divergent) CPU route with the legacy 8192-float cap.
- No default-on promotion: the feature remains permanently opt-in default OFF (r662 decision), and the
  numeric register row `r642-moe-cpu-miss-pool` stays class `opt-in`.

## Records

- `WORKLOG.md` 270101.015; `INVARIANTS.md` r728; `patches/README.md` 270101.015;
  `CONTRIBUTORS.md` (PR #712, `register`); `MANIFESTS.md` gate 87 + r728 row;
  `ENVIRONMENT.md` §69, `DIAGNOSTIC.md` §69, `GREEDY-PURITY.md` §130;
  `benchmarks/2027-01-01-pr712-moe-cpu-pool-rdna4-parity.md`; `archive/work/pr-712-moe-cpu-pool-rdna4-parity-r728/`.
