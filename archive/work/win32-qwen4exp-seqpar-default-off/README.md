# Windows WDDM: disable `LLAMA_SEQPAR` by default on `_WIN32` (`qwen4exp`)

- **Target baseline**: `v19-8e821c729-r476` (`origin/main` commit `6833cd3c`)
- **Target layer block**: `0010` (`qwen4exp` sequence parallelism)
- **Patch**: [`0001-win32-qwen4exp-seqpar-default-off.patch`](0001-win32-qwen4exp-seqpar-default-off.patch) (1 file: `src/models/qwen4exp.cpp`, 2 hunks, strict zero-offset `git apply --check -v` verified against `v19-8e821c729-r476`)

## Root Cause

On Linux with direct GPU-to-GPU PCIe P2P, `LLAMA_SEQPAR=1` reduces `qwen4exp` prefill work by splitting token-local ops (`HC`/norms) across ranks and exchanging token halves via copy-engine `reduce_scatter` + `all_gather`.

On **Windows WDDM**, direct GPU-to-GPU PCIe P2P is unavailable: every `hipMemcpyPeerAsync` inside `ggml_cuda_ar_ce_all_gather_bf16` bounces through host staging memory under WDDM scheduler serialization. On `Qwen4-35B-A3B` (40 layers = **80 `all_gather_token_axis` collectives per ubatch**), those host-bounced gathers add ~260 ms per 2048-token ubatch (~2.5 s per 16K prompt) — far outweighing the halved token-local compute, regardless of whether AllReduce uses the copy engine (`1 MiB`) or the kernel fast path (`1 GiB`).

## Change

- Guard the default value of `LLAMA_SEQPAR` in `qwen4exp_seqpar_enabled()` (`src/models/qwen4exp.cpp`) with `#ifdef _WIN32`: default **off** on Windows, still explicitly opt-in via `LLAMA_SEQPAR=1`.
- Update the one-time `qwen4exp_seqpar_not_engaged` INFO message on Windows to distinguish default-off from explicit `LLAMA_SEQPAR=0`.
- **Zero change on Linux / non-Windows platforms.**

## Verification (2× AMD Radeon AI PRO R9700 `gfx1201`, Windows 11, ROCm 10.0)

### 1. `llama-bench` (`Qwen4-35B-A3B-Heretic Q4_K_M`, `-sm tensor`, `-fa 1`, `-b 2048 -ub 2048`, 3 reps)

```text
Configuration                              pp2048 (avg +- sd)     Delta vs SEQPAR=1
-----------------------------------------------------------------------------------
AR=1M (upstream default)  LLAMA_SEQPAR=1   2543.2 +-  18.7 t/s    baseline
AR=1M (upstream default)  Default (WIN32)  3566.1 +- 100.5 t/s    +40.2%
AR=1G (kernel AR)         LLAMA_SEQPAR=1   2612.4 +-  14.6 t/s    baseline
AR=1G (kernel AR)         Default (WIN32)  3911.3 +- 146.5 t/s    +49.7% (up to 4067 t/s)
```

### 2. End-to-End `llama-server` 16K Prefill + Sidecar MTP (`n_max=5`, `-sm tensor`, `ctk/ctv q8_0`, `temperature=0`)

```text
Arm                         Prompt (15792 tok)          Decode (128 tok)       Draft Acc     AR Warn
----------------------------------------------------------------------------------------------------
Baseline (LLAMA_SEQPAR=1)   2082.4 t/s (7584 ms)        79.4 t/s               81/226 (35.8%)  0
Fixed    (WIN32 default)    3103.0 t/s (5089 ms, +49%)  86.0 t/s (+8.3%)       84/214 (39.3%)  0
```

- Single-GPU and non-`-sm tensor` paths never enter `LLAMA_SEQPAR` and are unaffected.
- Numerics: disabling `LLAMA_SEQPAR` removes the 80 BF16 wire roundings per ubatch inside `all_gather_bf16`, keeping the residual stream in pure F32.
