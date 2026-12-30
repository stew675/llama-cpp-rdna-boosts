# Next-session prompt — FA long-KV prefill (WP0 + WP1.1 done; start WP1.2/WP1.3 + WP2)

Status: **ACTIVE (2026-12-30, end of WP0/WP1.1 session).**  Read [`README.md`](README.md),
[`DESIGN.md`](DESIGN.md), [`IMPLEMENTATION-PLAN.md`](IMPLEMENTATION-PLAN.md) and
[`results/2026-12-30-wp0-wp1.1-session.md`](results/2026-12-30-wp0-wp1.1-session.md) before changing
anything.

Repo: `/home/stew675/llama-cpp-rdna-boosts` (branch `fa-longkv-prefill`).  Fork worktree:
`/home/stew675/llama.cpp` on WIP branch **`fa-longkv-exp`**, commit **`4635fe3fb`** (on r697
`1dce914f4`); `build-rocm` is built from it.  Snapshot:
`patches/fa-longkv-exp-2026-12-30.patch` (plus separate `wp0-test-cases-{rocm,vulkan}.patch` and
`wp1.1-native-prefill-head512.patch`).  Vulkan reference `~/vanilla/llama.cpp/build-vulkan` is
clean again (upstream `96585a55b`; its temporary WP0 harness patch is saved in `patches/`).
Box: `radix`, one R9700 / gfx1201, ROCm 10.2, local work only (no `ssh`).
Target model: `/llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf`.
Cross-model (head-256): `/llm/models/Qwen3.8/27B/Q4_K_M/Qwen3.8-27B-UD-Q4_K_M.gguf`.

## State left by WP0 + WP1.1

- **WP0 done:** model-shaped `test-backend-ops` cases (WIP harness in `fa-longkv-exp`, patches under
  `patches/`), op baselines on r697 and Vulkan (`results/wp0-baseline.md`), kernel census +
  VGPR/scratch (`results/wp0-census.md`), and the calibrated campaign KLD base:
  `~/.cache/rdna-boosts/gates/fa-longkv/prefill-logit-gfx1201-gemma-4-26B_q4_0-it-kvq8_0-ch3-rocm-10.2.0-gfx120X.kld`
  (`--model gemma-4-26B_q4_0-it.gguf --corpus prompts/fa-family-switch-gemma4-26B-A4B.txt --ctx 2048
  --chunks 3 --kv q8_0`, base PPL 2.1436, r697 build `1dce914f4`).
- **Corrected head-512 baseline:** the archived 44.5/29.1 TF fullmask numbers were the predecessor's
  Q-in-LDS prototype row, not r697.  r697 exact fullmask head512 GQA8 q8_0 is **~17-18 TF staged**
  (~19-22 TF native) at both kv=16K and 65K vs **Vulkan ~50 TF**; the r697 row spills 1312 B/thread
  (VGPR 256).  Prefill GEMM is already ahead of Vulkan (~15-30 % at model shapes); decode short-K
  dense/MoE and lm_head parity remain (WP4/WP5).
- **WP1.1 implemented and validated (WIP only):** `ggml_cuda_fa_prefill_stages(cc, head_dim)` in
  `fattn-common.cuh` (used by `launch_fattn` and `fattn.cu`'s `stage_eligible`) makes RDNA4
  head > 256 read the q8_0 cache natively while head ≤ 256 keeps the staged F16 arena (RDNA3_5
  unchanged native; RDNA3_0 unchanged staged).  Gemma4 pre-change A/B: +6.8..8.5 % @ d16384,
  +12.3..13.7 % @ d65536, decode unchanged; post-change default equals/beats it; Qwen3.8-27B
  head-256 within noise.  KLD vs pre-change base **0.000000 / 100.000 %**; FA head-512 q8_0
  **13/13 PASS**.  No new env/option/block/TODO; not promoted.

## First actions next session

1. Read `AGENTS.md`, `DESIGN.md`, `IMPLEMENTATION-PLAN.md`, `results/2026-12-30-wp0-wp1.1-session.md`,
   relevant `INVARIANTS.md`/`GREEDY-PURITY.md` FA/numeric sections.  Do **not** modify delivery
   `patches/`, `release.json`, blocks or `TODO.md`; do not create a new block; nothing here is
   promoted.
2. Continue on `~/llama.cpp` branch `fa-longkv-exp` (or a new WIP branch off it).  Keep one source
   path for ccache; never pass `EXTRA_CMAKE_FLAGS`.
3. **WP1.2** exact/family-switch generic head-512 row config experiments (measure VGPR/scratch,
   op TFLOPS at kv=16384/65536 with fullmask/causal, end-to-end).  The predecessor's Q-in-LDS
   prototype row `(256,1,64,96,64,64,1,false)` / `K2=V2=64` reached ~41.6-44.5 TF at kv16K but
   ~29 TF at kv65K and is a non-exact family switch: it owes a calibrated family-switch KLD record
   (`gate-prefill-logits.sh --record --family-switch --ab "<fallback env>"` — the campaign only has
   the default base so far; record the family-switch base/control when a candidate switch exists).
   Test exact-preserving knobs (Q_in_reg=false twin is known slower; occupancy/sched fences if
   arithmetic-neutral) and block-order/cache-hint experiments (WP1.3).
4. **WP2** dedicated head-512 / GQA-8 prefill kernel (generalize `fattn-prefill-rdna4.cu` from
   PP_D=256/PP_GQA=6 to 512/8, A1a Q in LDS first; target `pp8192 @ d65536` within 2 % of Vulkan,
   no regression on head-256 GQA-6 PP path).  Validate with op correctness (WP0 harness now has
   head-512 q8_0 causal packed/derived, partial blocks, kv > 6144), op perf, family-switch KLD gate,
   width probe, greedy text, end-to-end DESIGN §1 command + Qwen3.8 cross-model.
5. After WP1/WP2 measurement, run the **WP4** fusion/launch census (no blind Vulkan epilogue
   porting; only exact or family-switch-gated wins).
6. Record every result under `wip/fa-longkv-prefill/results/` with model, command, kernel/row and
   raw numbers; report findings to the maintainer before any delivery-affecting change, and ask
   before any new env var / option / block / TODO / default policy change.
