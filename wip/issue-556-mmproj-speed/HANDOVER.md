# HANDOVER — cold-session prompt for `wip/issue-556-mmproj-speed`

Paste the block in §1 as the first message of a fresh session (repo checked out on `main` at the r554 tree,
`6912d7df`).  §2 is the one-command sanity check.

---

## 1. The prompt

> Work in `~/llama-cpp-rdna-boosts` (delivery repo, `main` at r554 `6912d7df`), and read
> `wip/issue-556-mmproj-speed/README.md` first — it is the record of the investigation so far for GitHub issue
> #556 ("Qwen4-35B-A3B – decode speeds 35 % slower when not using `--mmproj`").
>
> **The finding in one paragraph.**  On `/llm/models/Qwen4/35B-A3B/Q8_0` with the runme MoE config
> (`-ncmoe 48 -lme mirror --kv-unified --cache-type-k/v q8_0 -ncmoe 48`), decode speed is not one number but
> one of **three modes**: ~48 t/s (no `--mmproj`, or `--mmproj --no-mmproj-offload`, or an unlucky 1-in-4 fresh
> `--mmproj` process), ~68 t/s with `GGML_MOE_DEVREMAP=0` **or** `MOE_HOST_POOL_COLD=0` (either arm,
> deterministic), and ~85 t/s with `--mmproj` on the GPU **or** when another process holds 600–860 MiB of VRAM
> (a plain `hipMalloc`).  So the free VRAM on the card at decode time is the switch, not the multimodal code
> path (prompt/template/tokens, greedy text, op counts, kernel configs, graph replay census, MoE census and
> H2D copy counts are all identical across modes).  The difference is carried entirely by the MoE expert-cache
> path: the sync-free decode device remap (`GGML_MOE_DEVREMAP`) reading admission-rejected ("cold") experts
> in place from the pinned host pool's device alias over PCIe (`MOE_HOST_POOL_COLD`).  Any serialisation
> (`rocprofv3 --kernel-trace`, `GGML_CUDA_OP_TIMING=1`, `gdb`) erases the difference.
>
> **What I need you to do** — track this to a reliable, deterministic fast mode (~85 t/s without `--mmproj`),
> not the 68 t/s middle mode, and answer why the VRAM level flips the DR+COLD path:
>
> 1. **Re-measure on r554** (every number in the README is from the r552 tree): build `~/llama.cpp` at
>    `release.json.base` + `scripts/apply-all.sh` (or `~/bin/build-llama-rocm` if already the r554 set), then
>    run `python3 wip/issue-556-mmproj-speed/arm.py` for `nomm`, `mm`, `nomm GGML_MOE_DEVREMAP=0`,
>    `nomm MOE_HOST_POOL_COLD=0`, `mm --no-mmproj-offload`, and `nomm` + a holder
>    (`wip/issue-556-mmproj-speed/hold.cpp` or `wip/bench-56gb/gpu-ballast`).  Pin `MOE_EXPERT_HEATMAP=load`
>    for cross-process comparisons and run N≥6 fresh processes per arm to see the distribution.
> 2. **Find the actual trigger.**  Instrument the free-VRAM reads on the decode path (the candidate is
>    `ggml_cuda_pool_floor_refuses()` in `ggml/src/ggml-cuda/ggml-cuda.cu` ~line 1141, the 512 MiB
>    `GGML_CUDA_POOL_MIN_FREE_MIB` floor while `moe_cache_floor_active()`; the existing
>    `wip/vram-headroom-audit/hipalloc-trace.so` interposer can log `hipMemGetInfo` callers) and check whether
>    it fires — or whether the trigger is the driver/PCIe host-access path itself, by measuring a small HIP
>    kernel reading the pinned pool's device alias with 0 vs 860 MiB of a `gpu-ballast` holder.
> 3. **Pin the DR+COLD mechanism**: the one-call-late lag policy in `devremap_prep_locked`
>    (`ggml/src/ggml-cuda/moe-expert-cache.cu` ~13 960) drops a lag when `dr_lag_host[cap] != dr_lag_seq`;
>    count lag-skips / policy runs / fills / cold serves per mode; the in-kernel cold branch is
>    `ggml/src/ggml-cuda/mmvq-moe.cu` (~115).  Decide whether mode A is cold reads being slow or the fills
>    overlapping differently.
> 4. **Explain the 1-in-4 slow `--mmproj` process** (same logs, same census): test the mmap/page-cache/driver
>    release hypothesis (`--load-mode none` vs `mmap`, `drop_caches` between runs, a sleep between runs, and
>    whether the `gpu-ballast` holder arm is bimodal too or stable).
> 5. **Propose the fix** so the fast mode is deterministic and available without the projector (fix the
>    cold/DR path, or its placement/policy; or at minimum remove the mode-A cliff and document the mode-B
>    floor).  Any code change is a block amendment (blocks `0006`/`0008`/`0009`/`0015` lines) and **the
>    maintainer's approval is required before cutting/amending a block** — report findings and options
>    before any commit that touches `patches/`.
>
> **Repo rules to keep**: `wip/` is never applied and nothing here goes into `patches/` on its own; no new
> `TODO.md` item without asking (issue #556 is the handle); docs-only record updates owe no gate, a patch
> change owes `scripts/validate-set.sh` plus the gate row for the changed code (for this area:
> `gate-host-pool.sh`, `gate-moe-promise.sh`, `gate-moe-residency-repro.sh`, `gate-prefill-logits.sh`,
> same-seed greedy text with `MOE_EXPERT_HEATMAP=load`); never run benchmarks in parallel; `llama-cli` needs
> `--single-turn` and everything blocking goes in `timeout`; never push to upstream llama.cpp; record the day's
> work at the top of `WORKLOG.md` (today's entries are in that file, roll over at a new day) and update
> `wip/CAMPAIGNS.md` + the campaign README as you go.  Do not edit the old dated records.
>
> Start by reading `wip/issue-556-mmproj-speed/README.md` in full, then post your plan for step 1–3 before
> running the matrix.

---

## 2. Sanity check (one arm, ~30 s)

```sh
cd ~/llama-cpp-rdna-boosts
python3 wip/issue-556-mmproj-speed/arm.py check_nomm nomm
python3 wip/issue-556-mmproj-speed/arm.py check_mm   mm
```

Expected on the r554 build: `check_nomm` ≈ 47–48 t/s; `check_mm` ≈ 85 t/s (≈ 1 in 4 fresh processes lands at
≈ 47.6 instead).  If both read the same, start with §1 step 1 — the box state (page cache, GPU driver state
from a previous run) may need a clean start.
