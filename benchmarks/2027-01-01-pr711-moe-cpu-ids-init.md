# PR #711 -- MoE `cpu_ids_dev` cross-stream init ordering and rollback (r727, 2027-01-01)

**PR.**  `@zhq445078388` / `yikuaier <445078388@qq.com>`, branch
`wip/fix-moe-cpu-ids-init-order-r722`, `0001-fix-moe-cpu-ids-init-order-r722.patch` (3 files, +664/-10, cut
against r722, applies cleanly to r726).  Correctness/robustness fix in the opt-in CPU-miss pool's cold
sizing path: no kernel/arithmetic change, no new env var, option, `#define`, hub-header edit or block.

**Finding and fix.**  `ggml/src/ggml-cuda/moe-expert-cache.cu` `alloc_all_locked()` published
`t.cpu_ids_dev` / `cpu_ids_cap` / `cpu_ids_host` immediately after an async `cudaMemset` on the legacy
default stream (stream 0); ggml-cuda compute streams are `cudaStreamNonBlocking` (no implicit stream-0
ordering).  The old loop also published the device pointer before `cpu_ids_host.assign()` (a host
`bad_alloc` left a half-initialised table and an exception escaping the API), ignored the `cudaMemset`
result and had no sync-failure rollback.  The patch pre-counts eligible tables and reserves the pending
vector, pre-allocates each host shadow before `cudaMalloc`, frees/clears uncommitted state through a local
RAII guard, synchronises the default stream once per device on the cold path, and commits the
pre-allocated host buffers/device pointers with a `noexcept` swap.  `MOE_CPU_MISS_POOL` unset/`0` still
skips the block entirely (`moe_cpu_pool_disabled_by_env()`).

**Contributor evidence (Windows 11, 2x R9700 gfx1201) -- recorded as theirs.**  Release unit test 64/64
PASS with clang++/MSVC/Ninja, three `--legacy*` counterexamples RC=1; 3-arch clang++ warning audit
gfx1100/gfx1151/gfx1201 16==16 (+0 new); dual-R9700 Qwen4-35B-A3B Q4_K_M `-sm tensor`
`MOE_EXPERT_CACHE_MIB=1024`: `MOE_CPU_MISS_POOL=0` exact content/tokens parity vs base r722;
`MOE_CPU_MISS_POOL=1` two rounds clean (`both_armed=True`, `batches=27862 jobs=42165`, 0
timeouts/overflows/CUDA errors, stop rc 0; `pool1_rounds_sha_equal=False` without their separate
numeric-parity PR, reported factually and not claimed by this fix).

**Linux validation (this delivery, tree `0f963bf8ac692213fb4e761732601ce89c8f44d7`, derived tip `fdfde7b`,
release `v20-2836c22f3-r727`).**
- `validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, rung 0 unexplained /
  0 moved / 1 new, closure 22 within ratchet 32, block syntax 73 within 76, hub churn 0, credit 0 debt,
  numeric 118 rows); whole-set `all` builds rc 0 on gfx1201 (`soar`), gfx1100 (`fingon`) and gfx1151
  (`halo`); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4
  environment-exempt, `test-moe-cpu-ids-init` required as the tenth delivery test).
- `test-moe-cpu-ids-init`: 64/64 PASS under `-DNDEBUG` with g++/clang++ `-Wall -Wextra -Werror`, and all
  three `--legacy-unord-publish` / `--legacy-no-rollback` / `--legacy-host-alloc-fail` modes RC=1; also run
  on gfx1100 and gfx1151.  The test is a mock state-machine mirror (not linked production code); the
  production oracle is gate 87 plus the three-arch build.
- Gate 87 `scripts/gate-moe-cpu-pool.sh` **PASS** on gfx1201 and gfx1100: default and explicit-off arms
  silent and hash-equal, opt-in `auto`/explicit-share arms armed and ran (`gpu_timeouts=0 gpu_overflows=0`),
  timeout/invalid/overflow fault arms logged `status=6/1/4` and read the off hash (0-ULP fallback), GPU
  journal clean.  Extra 2-device `-sm layer` opt-in arm on gfx1201: both devices armed (`doorbell=57984 B`)
  and completed (`batches=460 jobs=1311`, `gpu_timeouts=0 gpu_overflows=0`).  gfx1151 (`halo`)
  `MOE_CPU_MISS_POOL=auto` 35B arm dormant (0 armed lines, rc 0).
- Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** against the r725 base (base PPL 5.9322);
  `gate-host-pool.sh` **64/64** (`156 chars sha=83d058e8af9c`, tsplit `e8e834bc572a`); `gate-moe-promise.sh`
  PASS; `gate-host-expert-text.sh` 3/3 (`339 chars sha=6081bf0ddec4`, ROCm pin `bed4f0c88454`);
  `gate-moe-residency-repro.sh --quick` PASS (claim `5b864cccc2a1`, pressure/trigger agree, evictions 9341,
  acceptance 0.67568); `gate-fusion-alias-copy.sh` PASS; `gate-state-pipe.sh` PASS; `gate-spec-purity.sh
  --no-probe --no-four-axis` PASS (q8_0 `0fc94bf844e5`, bf16 `9fde951db8b9`); `gate-moe-cache-cli.sh
  --no-prefix` PASS; `gate-optional-build.sh` SKIP (0 optional).
- MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp
  n3 vs none) `none == draft-mtp` all axes: R `9274 87870767ff66`, P `6226 83c8ddd5aac7`, C `12654
  8a6a5dbf15cb`, K `2173 b99f18798b64`.  `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0 (27B Q8_0,
  3-GPU tensor, q8_0 KV, TG 31.33 / 133.46 / 224.31 t/s).  Coherence 4B Q8_0 `111 chars sha=7e6229b260f6`
  (1-GPU layer and 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars
  sha=7e6229b260f6`; GPU journals clean on all three boxes.
- Not run: Windows real-silicon arms (the contributor's, no Windows host); NVIDIA/CUDA compile (no NVIDIA
  host; the change is arch-neutral host code in one shared .cu).
