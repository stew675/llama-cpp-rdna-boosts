# Correctness-audit campaign handover (next session)

**State after r556 (2026-12-18, `v20-c4b6890f8-r556`, fix commit prepared; release actions pending sign-off):**
A4 (r555) and A8 (r556) resolved; A1-A3, A5-A7 and the policy/record work remain open.  `README.md` carries the
per-item status table and the active list; `AUDIT.md` and `AUDIT-r542.md` are dated snapshots (do not rewrite
them); `RESOLUTION-A4.md` and `RESOLUTION-A8.md` are the templates for a resolved item; `TODO.md` #474 is the
open handle.  `archive/work/rdna3-mmb-bf16-precision/` holds the closed A8 measurements and raw logs.

**Files to read first:** `AGENTS.md`, `TODO.md` #474, this campaign's `README.md`, `AUDIT-r542.md` (item details
and §5/§6), `RESOLUTION-A4.md`, and `benchmarks/2026-12-18-moe-kq-f16-default-revert.md` (the pattern of a
confident-point A/B, a BF16 baseline comparison, the per-type sweep, perf with `--lazy-mode off`, gates and
records).

**Environment:** this repo (`~/llama-cpp-rdna-boosts`) holds `patches/` and the records; `~/llama.cpp`
(`rdna-boosts` branch, build with `~/bin/build-llama-rocm`, ROCm 10.2) is where blocks are amended and rebuilt;
local models live under `/llm/models/` (including the Qwen4-35B-A3B BF16 baseline at
`/llm/models/Qwen4/35B-A3B/BF16/`).  Always use `--lazy-mode off` for performance arms and pin
`HIP_VISIBLE_DEVICES` / `ROCBLAS_USE_HIPBLASLT=0` as the gates require.

## Continuation prompt

```
Continue the correctness-divergence campaign in ~/llama-cpp-rdna-boosts/wip/correctness-audit-2026-12-15/
at the r556 checkpoint: read README.md (item status and active list), AUDIT-r542.md (item details and §5/§6),
RESOLUTION-A4.md, RESOLUTION-A8.md and the two benchmark records first.

Goal: pick ONE remaining open item from the active list, investigate it, and drive the fix through to
release.  The campaign resolves one item per session.

Current active items: A1 LLAMA_HC_MIX_Q6K, A2 LLAMA_FUSED_HC_MIX, A3 LLAMA_FUSED_DSV4_HC_PRE/_POST,
A5 LLAMA_SEQPAR, A6 GGML_CUDA_MMB_TINY_BF16_XH / GGML_CUDA_MMB_BF16_DENSE, A7 GGML_CUDA_MMB_ROUTED,
plus the remaining record contradictions (§5) and the default-on numeric policy / gate instrumentation (§6).
A4 is resolved at r555 and A8 at r556.

The delivery mantra: "Correctness always has priority over performance, but having both at once is ideal!"
and "Any change that trades speed for correctness must never be enabled by default".  If an item is simply a
default that should not be a default, verify that disabling it restores passing numerics and revert the
default (keep the faster path as an opt-in switch).  If there is no passing option, investigate and fix it.
Use a BF16 baseline (for example /llm/models/Qwen4/35B-A3B/BF16/) for PPL/KLD direction checks where it
helps; always use --lazy-mode off for performance measurements.

Follow the repo flow: measure at a confident point (prefill-logit gate with the exact fallback arm, not just
the old unconfident point), check for any coupled switch/path that must stay default-on, amend the owning
patch block(s) in ~/llama.cpp, regenerate patches and release.json, run validate-set.sh, the whole-set all
build and the relevant gates, record evidence, update WORKLOG.md / INVARIANTS.md / DIAGNOSTIC.md /
ENVIRONMENT.md / patches/README.md and a benchmark record, mark the item RESOLVED in this campaign's
README.md status table and remove it from the active list (update wip/CAMPAIGNS.md and TODO.md #474 status
accordingly), then release and post a follow-up reply to GitHub issue #558 without emdashes covering what
was investigated, what was found, what was fixed, the results, and how users can restore the speed gain.

Before cutting a release/tag/push, stop and ask the maintainer for sign-off unless already authorized.
```
