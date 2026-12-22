# wip/kv-window-parity — close the `--kv-window` vs `--kv-stream` gap, quality first

**Status: CLOSED and ARCHIVED 2026-12-22.**  Seeded 2026-12-21 after r585 (record landed on r586; the first runs were on the r585 binary and r583 reference base, before r586's Windows MoE heat-map persistence).  The campaign's main finding shipped in **r587** as a block `0014` amendment — direct ROCr/HSA SDMA async-copy KV stage fills, default on, `LLAMA_KV_STAGE_HSA=0` kill switch, bit-identical to the resident cache, +33–37 % decode at, across 96K–240K (`WORKLOG.md` 261221.033).  r590 carried the multi-host r587 validation closeout (gfx1201/gfx1100/gfx1151, 2/3-device `-sm layer`, row-split decline; `WORKLOG.md` 261222.001/.002), and r592 fixed the related issue #603 first-fill-in-capture bug in block `0016` (`WORKLOG.md` 261222.009).  PR #598 was rejected as a delivery change and `--kv-stream` was not adopted.  Residual leads not pursued here — Qwen3.8 q4_0 stage-dead / missing native pair, the `--fit` shortfall attribution, the prefill path and the remaining exact gap to `--kv-stream` at deep spill — remain recorded in `results/RESULTS.md`; no `TODO` handle was taken.  The record below is the historical campaign log.  Reference implementation: **contributor PR
#598** (`katalystnord:wip/kv-stream-r583`, head `84232f54`), which is **not merged as-is**; this campaign used its
patches only as a measurement/analysis reference.

## Goal

Use PR #598's `--kv-stream` as an A/B reference to find **why** our lossless, model-agnostic `--kv-window`
(block `0014`, including the overlapped stage shipped in r421) trails it at depth on some shapes, then fix the
real weak spots in our implementation so the delivery is ahead everywhere it can be while staying quality first:

1. **Quality first:** `--kv-window` stays lossless and byte-identical to the resident cache; no numeric change is
   accepted to chase a rate.  If a gap cannot be closed without changing attention arithmetic, the delivery is at
   most as close as an exact design can be, and the trade is recorded rather than silently taken.
2. **Speed second:** close the decode and prefill gap under **matched memory budgets**, then validate on
   gfx1201/gfx1100/gfx1151 and multi-device (`-sm layer`, `-sm tensor`) with the normal delivery gates.
3. **Do not adopt `--kv-stream` as the long-context path** unless a later maintainer decision reverses this: it
   requires `-fa on`, head 256, uniform K/V width, one sequence or unified cache, q8_0/q4_0 KV pairs, refuses
   `--kv-window`/`--kv-attendance-pool`, and changes greedy text.  Our job is to learn from its mechanisms, not to
   replace the window with a narrower, non-bit-exact mechanism.

## What PR #598 claims, and what its own record actually supports (2026-12-21 audit)

The PR's head-to-head is real data and useful, but several of its claims are **confounded by its own protocol**
and it is not a promotion candidate as submitted.

| # | claim in the PR | evidence in the submitted files | verdict |
|---|---|---|---|
| 1 | "kv-stream decodes faster than `--kv-window` from 96K up on both models" | The two arms are not memory-matched.  On Qwen3.8-27B IQ3_S the `--kv-window auto` arm got **45,152 resident cells = 794.4 MiB** and left **2,531 MiB free** (`results/r580/kv-window-fit.txt`: `s38-kvw-1`), while kv-stream got `--kv-resident-mib 450 --kv-resident-mib-decode 1600` and left **1,789 MiB free** (`r580-kvw.jsonl`).  On Qwen3.6-35B-A3B the window arm got **23,844 cells = 247.6 MiB**, leaving **3,441 MiB free**, while kv-stream got **1,024 MiB** resident and left **1,632 MiB free**.  Their own hand-set `--kv-window 90112` arm (1,682-2,665 MiB free) is much closer to the kv-stream arm: Qwen3.6 reads 43.7 vs 45.2 t/s at 96K (+3 %), 31.6 vs 33.9 at 160K (+7 %), and **18.9 vs 28.3 at 240K (+50 %)**.  That last row at nearly equal spill is the genuine signal; the `auto` rows mostly compare a 2x-4x smaller resident budget. | **Overstated / confounded.**  The 240K Qwen3.6 residual is worth investigating; the `auto` comparison is not a fair rate claim. |
| 2 | "on one binary, on your tree" | Speed was measured on **r580** (`b61152440`), not on r583/r585; r583 was used for exactness/tests only.  The eval kit (`commands/lib.sh`) exports non-default settings for **every** arm: `GGML_CUDA_FA_STAGE_MAX_MB=1` (the documented "never stage" arm for the FA prefill arena), `GGML_CUDA_MMB_CACHE=0`, `GGML_MOE_HOST_OFFLOAD=0`, `MOE_HOST_TIER=tensor`, `MOE_EXPERT_CACHE_MIB=0`, `LLAMA_RS_REPLAY=1`, `LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP=0`, `GPU_MAX_HW_QUEUES=2`, `HSA_USERPTR_FOR_PAGED_MEM=0`, `HSA_SVM_FOR_PAGED_MEM=0`.  Some of these (notably `FA_STAGE_MAX_MB=1` with `-ctk q4_0` on the Qwen3.8 arm) disable delivery paths that the comparison is meant to grade.  They are not disclosed as deviations from the delivery defaults. | **Confounded and not the shipping configuration.**  Re-run on the current tree (r585/r586) with defaults, and show both default and any deliberately pinned environment. |
| 3 | "kv-stream gains speed by reducing precision" (maintainer's recollection) | **Not supported by the PR.**  Both Qwen3.8 arms use `-ctk q4_0 -ctv q4_0`; both Qwen3.6 arms use `-ctk q8_0 -ctv q8_0`.  kv-stream's text differs because its **paged decode/prefill kernel arithmetic** (different summation order) differs from the stock kernel; the PR proves this with a contiguous cache + `GGML_CUDA_PAGED_DECODE_CONTIGUOUS=1 GGML_CUDA_RDNA4_K_Q4_0=1` control giving kv-stream's exact text (`c8a5c9d0cbff`), not because the KV is stored at lower precision.  It does, however, add q4_0 paged kernels to a delivery build whose compiled FA set does not otherwise give q4_0 a native decode/prefill kernel, and its arm ran with `FA_STAGE_MAX_MB=1`; that kernel/type coverage is a **real** confound on the Qwen3.8 arm. | **Partly right, mostly the wrong cause.**  The speed gap is arithmetic/kernel coverage + memory budget + overlap, not lower KV precision. |
| 4 | "our path is untouched; switch off equals plain stew" | Checked by 4-prompt greedy equality on r580 and r583, plus two `test-backend-ops` subsets (`nr=8`, `hs=256,nh=4,nr=6`) and `test-fa-lse`.  No `validate-set.sh`, no full `test-backend-ops`, no prefill-logit gate, no Windows/Vulkan build, no multi-device or RDNA3 arms.  The patches touch `ggml.h`, `ggml-impl.h`, `ggml.c`, Vulkan source listing, CMake, and the KV/memory/context graph. | **Insufficient for a delivery change.**  Good smoke evidence only; a full gate ladder is owed if any of it is ever promoted. |
| 5 | "quality at depth" | 192-step next-token agreement against older dense references (Qwen3.8 188/192 = 97.9 %, Qwen3.6 190/192 = 99.0 %, references from r555/r578) and 8 needles per model at 98K/246K.  No KLD/top-p gate, no repeat/determinism arm, no same-config text reference against the shipped build at depth.  The PR itself says the texts differ from the first generated token. | **Not a delivery purity result.**  Under `GREEDY-PURITY.md` a different attention kernel/summation order is a different numerics regime and needs a KLD gate; our window is bit-identical. |
| 6 | "`--fit` does not count the drafter" | Their own logs show `--fit` targets 3,584/5,120 MiB free while actual free after load is 2,531/3,441 MiB (short by ~1.0-1.7 GiB), and 2,048 MiB target left 489 MiB.  But the shortfall is not isolated: the KV stage ring also grows with the spill and is not part of that simple subtraction, and the observation is on r580.  Whether the drafter, the stage ring, or another allocation is the missing term must be measured directly. | **Plausible lead, attribution unproven.**  Test immediately; if it is a real `--fit` accounting defect, fix it in the same campaign (no TODO). |
| 7 | eligibility and coverage | Needs `-fa on`, head 256, same K/V width, one sequence/unified cache, q8_0 K + q4_0/q8_0 V or q4_0 K + q4_0 V; refuses `--kv-window` and `--kv-attendance-pool`; refuses a backend without the paged op; draft/MTP contexts do not stream; two-lane prefill stays single lane.  Only one RX 9070 16 GB (gfx1201, PCIe 4.0 x16) was tested; no multi-device, gfx1100, or gfx1151 arms. | **Narrower than `--kv-window`, not a replacement.**  Any mechanism we borrow must keep our model/type/device coverage. |
| 8 | packaging and credit | Six patches on r583, strict `git am --whitespace=error`; proposed CONTRIBUTORS rows with Achyudh Ram, Raymond Huang and David.  Credit/provenance must be verified (including third-party licence/attribution for the ROCm re-implementation) before promotion; not a wip-blocker. | **Defer to any actual promotion.** |
| 9 | "r583 tree builds (HIP gfx1201)" | On this Zen5 (AVX-512) box the six patches **do not compile**: `ggml-cpu/ops.cpp` (patch `0002`) calls `ggml_v_expf(__m256)` under `#if defined(__AVX2__)`, while `vec.h` defines only the `__m512` overload when `__AVX512F__/__AVX512DQ__` are set.  The author's Zen3 box has no AVX-512.  Our scratch reference build carries a local CPU-path wrapper (never in `patches/`). | **Build defect in the submission on AVX-512 hosts; reported to the submitter.** |

**Review request sent to PR #598 (not merged):** memory-matched arms, default environment (or every non-default
variable disclosed and A/B'd), a current-tree run, resident baseline, `LLAMA_KV_STAGE=0` control, multi-device and
RDNA3/RDNA3.5 arms, and a KLD/determinism-quality set.  The PR is rejected as a delivery change today; the
campaign below uses its patches as an experimental arm.

## Hypotheses for the gap (ranked)

1. **Our stage silently declines the verify-width class the PR's Qwen3.8 arm lives in.**  `--spec-ngram-mod-n-max 32`
   makes verify batches up to 33 rows; our stage only engages when `native_width` is true (`Q <= 8` on RDNA4), so
   every wide verify launch bypasses the stage and falls back to the unhidden in-place read / F16 path.  The
   archived campaign noted the 9..16 decline as a census note; the PR accidentally ran at 9..33.  Test with
   `GGML_CUDA_FA_STAGE_PROBE=1`, `LLAMA_KV_STAGE_DEBUG=1 -lv 4`, and compare `--spec-draft-n-max 4` vs ngram n_max
   32 with the same budget.
2. **KV type/kernel coverage on the q4_0 arm.**  Our build's compiled FA pair list does not give q4_0 a native
   decode/prefill kernel (the archived study used q8_0/q8_0), while the PR adds native q4_0 paged kernels.  The PR
   also exported `GGML_CUDA_FA_STAGE_MAX_MB=1`, which can disable the F16-staging path q4_0 relies on in our build.
   Re-run with q8_0/q8_0 and q4_0/q4_0, default env vs the PR's env, and test `FA_QUANTS` with q4_0 compiled if
   needed; keep the comparison on the same KV type.
3. **Resident budget, not just `--fit` guessing.**  At equal free VRAM / equal resident MiB, our window's
   cell-denominated `auto` gives away 2x-4x of the resident set.  Measure `--kv-window N` matched to the
   kv-stream resident budget; also check the `--fit` shortfall (drafter vs stage ring vs something else) and the
   phase-budget idea (`--kv-resident-mib-decode`, F3) as separate findings.
4. **Transport overlap at deep spill (the genuine 50 % residual).**  At 240K on Qwen3.6 with ~equal spill,
   kv-stream still leads 18.9 -> 28.3 t/s.  Isolate: our copy stream vs the PR's dedicated ROCr SDMA copy engine;
   ring depth/slots (2 vs 3/4); our graph-capture decline cost; copy/compute contention on the same copy stream
   with `-ncmoe` host-expert traffic; stage fill rate/waits and whether our fills are actually hidden.  Check the
   `LLAMA_KV_STAGE_DEBUG=1` fill-rate/waits/declines census and the archive's `DESIGN-overlapped-kv.md` rates.
5. **Prefill path.**  The PR's paged prefill/chunk-log-sum-exp vs our F16-staging / native prefill (and their
   `FA_STAGE_MAX_MB=1` env).  Measure prefill separately; recall the archived S3 result that a deep spill's own
   read path cost ~2 % at the delivery's ubatch, so any larger delta is probably a configuration/transport flip,
   not the KV itself.  Also check the PR's `--fit` shortfall and ubatch choice (`-ub 512` is not this shape's
   operating point on Flash-Next; dense 27B may differ).
6. **Something in the attention kernel itself.**  Once the arms are memory- and env-matched, compare op-level
   time at the same shape (`test-backend-ops perf` / kernel census) to separate the paged decode/prefill kernel's
   arithmetic speed from placement/transport.  Do not adopt a non-bit-exact kernel to win a rate; if the kernel
   is faster, find the exact equivalent (ordering/prefetch/row blocking) or record the trade.

## Configuration / protocol audit (2026-12-21 late, 261221.028)

Before trusting a window-vs-kv-stream rate, freeze the environment: **copy the `.moe-heatmap` sidecar to a
read-only file** (a concurrent `runme` rewrote it mid-investigation and moved the same 96K window arm ~17 %);
never use `GGML_CUDA_FA_STAGE_PROBE=1` or `-lv` on a rate arm (its per-launch events dropped the same arm
110.5 -> 87.6 t/s); and keep the speculator identical across the pair (Q4_K_M embedded MTP n3 read 39.6 t/s
against DFlash2 n7 58.3 at 240K under the same window).  On the maintainer's Q4_K_M `runme`, two concrete
config issues were found: `--kv-window 9112` (likely a missing zero for `90112`) and `-ncmoe 48 -lme mirror`,
which hosts all 40 layers' experts (18.7 GiB Q4) despite the file's own "NO -ncmoe" comment; `-ncmoe 0` on the
same runme raises 240K decode 48.2 -> 55.1 t/s.  `--load-mode dio` and graph capture were checked and do not
close the deep-spill gap; details in `results/RESULTS.md`.

## Initial A/B results (phase 1, 2026-12-21)

See [`results/RESULTS.md`](results/RESULTS.md) for the tables, raw JSONL and caveats.  Headlines:

- **Qwen3.6-35B-A3B + DFlash2 (q8_0 KV, `-ncmoe 22`, heatmap pinned)**: at 240K depth with ~equal
  resident KV (90,112-cell window ≈933 MiB vs `--kv-resident-mib 1024`), kv-stream reads **97.3 t/s**
  (at the 98.3 t/s resident rate), the window **62.0 t/s** with the stage or 61.7 with `LLAMA_KV_STAGE=0`.
  The stage really runs (`staged 109/110`, 54 GB/s fill, 0.014 ms wait exposure), so this is not a
  fill-wait failure at 240K.  The PR's `auto` rows were confounded by a 2x-4x smaller resident budget;
  the residual at matched budget is genuine and large.  Candidate mechanism: copy-engine/PCIe contention
  with the host-expert path (our stage uses HIP `copy_stream()`; kv-stream uses a separate ROCr SDMA
  engine).  Need interleaved repeats (10 % spread observed on this host-expert shape; the `-ub 512` arms trigger a CPU input-embedding/OpenMP spin — see results) and a copy census.
- **Qwen3.8-27B IQ3_S q4_0**: the window's stage **never engages** (`begin 0 calls`, `RING 0 slots 0 MiB`)
  because the delivery build's default FA pair list has no `q4_0-q4_0`, so q4_0 KV takes the f16-f16
  instance with no native operand; the PR adds native q4_0 paged kernels and its eval kit pins
  `GGML_CUDA_FA_STAGE_MAX_MB=1`.  Re-run on q8_0/q8_0 (native both sides) and/or a q4_0-compiled build
  before attributing the Qwen3.8 gap.
- **PR build failure**: the six patches do not compile on this AVX-512 box (see table row 9).
- The unpinned preliminary Qwen3.6 runs changed the model's `.moe-heatmap` sidecar and are moved to
  `results/prelim-unpinned/`; from here on every MoE arm pins `MOE_EXPERT_HEATMAP=load`.

## Plan of action

Each phase is measurement-first, one arm at a time, no parallel benchmarks, `HIP_VISIBLE_DEVICES=0` on this
one-R9700 box, `llama-cli` always `--single-turn --no-display-prompt`, no `-lv` on rate arms and `-lv 4` on
mechanism-census arms.

### Phase 1 — Reproduce the PR's numbers and expose the confounds (gfx1201, current r585/r586)

- Build the current tree at r585/r586 (`~/llama.cpp/build-rocm`); keep a separate reference build from PR #598's six
  patches on a scratch branch (never merged to `rdna-boosts`) in its own build dir.
- Harness: `client_depth.py`-style server client over a long text at depths 16K/96K/160K/240K, 256 tokens, greedy
  or the PR's MTP/DFlash config; record `pp_tps`, `tg_tps`, acceptance, `n_ctx_used`, VRAM free, `--fit` plan and
  `WINDOWED KV ENABLED` line, and the stage census.
- Matrix (Qwen3.8-27B IQ3_S + MTP/ngram; Qwen3.6-35B-A3B Q4_K_M + DFlash; local models are under `/llm/models/`):
  1. resident baseline (`--kv-window 0`, `--kv-stream` off);
  2. `--kv-window N` matched to the resident KV MiB (and free VRAM) of the kv-stream arm;
  3. `--kv-window N` with `LLAMA_KV_STAGE=0` (the stage's own contribution);
  4. PR env vs default env for the same `--kv-window` arm (isolates `FA_STAGE_MAX_MB=1` etc.);
  5. KV type arms: q8_0/q8_0 and q4_0/q4_0 (same on both engines);
  6. narrow verify (`--spec-draft-n-max 4`, no ngram) vs wide verify (PR's ngram-mod n_max 32) to prove the
     stage-decline hypothesis;
  7. their kv-stream arm on the same build, then our build if the patch applies onto the current tree.
- Record raw JSONL and the `--fit` / stage-census excerpts under `results/`.

### Phase 2 — Isolate the deep-spill residual

- With arms matched on resident KV bytes and free VRAM, split the 240K Qwen3.6 gap by:
  - stage on/off and slots 2/3/4 (`LLAMA_KV_STAGE`, `LLAMA_KV_STAGE_SLOTS`);
  - graph capture allowed/declined (the stage already declines capture by measurement);
  - copy-stream contention vs no host-expert traffic (`-ncmoe` on/off) and fill-rate/wait census;
  - the PR's contiguous paged-kernel opt-in (`GGML_CUDA_PAGED_DECODE_CONTIGUOUS=1`, `GGML_CUDA_RDNA4_K_Q4_0=1`)
    to separate its kernel arithmetic from its paging/transport;
  - prefill split with paged prefill vs stock/native (`GGML_CUDA_FA_STAGE_MAX_MB` unset vs 1).
- Fix in-flight: any confirmed accounting defect (`--fit` shortfall) or stage-engagement/width/type defect is
  fixed in the same change (block amendment per AGENTS.md; report findings first before any release commit).

### Phase 3 — Implement the exact fix and validate

- Candidate fixes stay lossless/text-identical: extend the stage's native-width / verify-width reach (if a
  bit-identical way exists), improve overlap/transport (dedicated engine only if an event-fenced copy stream is
  genuinely the limiter, with the F9 deadlock rule), or improve prefill staging; reject any numeric change.
- Validation before any promotion: same-seed greedy text identical across all arms; prefill-logit KLD 0.000000 /
  100 % (or the family-switch control if a dispatch moves); `gate-kv-residency.sh`,
  `gate-kv-window-split.sh`, `gate-state-pipe.sh`, `gate-park-idle-slots.sh`, `gate-spec-*` on the touched shapes,
  `gate-prefill-logits.sh`, multi-device (`-sm layer`/`-sm tensor`) and gfx1100/gfx1151 arms via `fingon`/`halo`
  as required; `scripts/validate-set.sh`; release ladder per `MANIFESTS.md`.
- Record: campaign results here, `WORKLOG.md` dated entries, `INVARIANTS.md` new facts (append), `patches/README.md`
  block note only when a block changes.

## Reference files / how to get the PR arm without merging it

- PR #598 head: `git fetch origin pull/598/head:pr598` in the delivery repo; its six patches are
  `git show pr598:wip/kv-stream-r583/000{1..6}-*.patch`.  They are cut against r583 (`a6cfdf590`); check whether
  they apply to the current tree before building.  Do not copy them into `patches/`.
- PR harness: `wip/kv-stream-r583/commands/{lib.sh,client_depth.py,...}`; note `lib.sh` exports the non-default
  variables listed above and uses `$HOME/models/gguf` paths that do not exist on this box.  Our harness under
  `tools/` pins local paths and `HIP_VISIBLE_DEVICES=0`.
- Local models:
  - `/llm/models/Qwen3.8/27B/GSQ-RCO-IQ3_S/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`
  - `/llm/models/Qwen3.8/27B/Q4_K_XL/Qwen3.8-27B-UD-Q4_K_XL.gguf`
  - `/llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`
  - `/llm/models/Qwen3.6/35B-A3B/Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf` (local DFlash2 is Q8_0, not the PR's
    Q4_K_M; note the difference when quoting acceptance/rate)
- Prompt: use the PR's `longtext.txt` (extract from `pr598:wip/kv-stream-r583/prompts/longtext.txt.xz` to a local
  cache) for comparability; otherwise a fixed local long prompt with its sha256 recorded.

## Rules

- Quality first: `--kv-window` remains lossless and byte-identical; no numeric change is smuggled into a speed fix.
- No new delivery block / renumbering / promotion without the maintainer's explicit approval; report findings
  before any delivery commit or release.  No new `TODO` item unless the maintainer asks; fix what can be fixed now,
  otherwise record here and ask.
- Never run benchmarks in parallel; one arm at a time; no `-lv` on rate arms; `-lv 4` only for census arms.
- Do not apply anything from `wip/` to the delivery or fork; this campaign's experimental branches stay separate.
