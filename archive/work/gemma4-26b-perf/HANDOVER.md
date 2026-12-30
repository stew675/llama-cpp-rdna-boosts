# Fresh-session prompt — Gemma4 26B-A4B QAT RDNA4/Vulkan parity

**Status (2026-12-29): campaign investigation/fix prototype DONE; queued for promotion.**
The deeper structural head-512 long-KV prefill work is parked in
[`../fa-longkv-prefill/`](../fa-longkv-prefill/README.md).
Next session should promote this prototype into a new release and then archive this campaign.

Continue the campaign recorded in `wip/gemma4-26b-perf/` (delivery repo
`/home/stew675/llama-cpp-rdna-boosts`, branch `gemma4-26b-perf-investigation`).
Read `AGENTS.md`, `INVARIANTS.md` entries relevant to FA/MMVQ, `GREEDY-PURITY.md`
width-purity rules, and `wip/gemma4-26b-perf/README.md` before changing anything.

Target model: `/llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`
(25.23 B, all weights Q4_0, 30 layers: 25 SWA head 256/GQA 2, 5 global head 512/GQA 8,
128 experts / 8 used). Single R9700 / gfx1201, ROCm 10.2. Vulkan reference build:
`~/vanilla/llama.cpp/build-vulkan` (base `96585a55b`, RADV R9700). Build with
`~/bin/build-llama-rocm` from `~/llama.cpp`.

Goal: get **both prefill and decode within 2 % of the Vulkan reference, or slightly
faster, across the full benchmark range** (no worse than 2 %). The user compares:

```bash
GGML_VK_VISIBLE_DEVICES=1 ~/vanilla/llama.cpp/build-vulkan/bin/llama-bench \
  -fa 1 -m /llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  -d 0,4096,16384,65536 -p 512,8192 -n 1024 -b 4096 -ub 2048 -ctk q8_0 -ctv q8_0
```
against the same command on `~/llama.cpp/build-rocm/bin/llama-bench` with
`HIP_VISIBLE_DEVICES=0`.

## State handed over

Fork `/home/stew675/llama.cpp` branch **`gemma4-perf-exp`** commit `914251a19`
(on top of `rdna-boosts` `c1bc3f069`) carries the experimental source changes; the
complete patch snapshot is `wip/gemma4-26b-perf/gemma4-26b-perf.patch` in this
directory (sha256 `5951ad75f960a9722aaff9d774b661d6cd544d1a323602ab433cb15e1992a5cd`).

Changes already prototyped (NOT in delivery `patches/`; no block or TODO handle):

1. **`ggml/src/ggml-cuda/fattn-mma-f16.cuh`** — RDNA4 head 512/ncols 32 MMA row:
   `if (is_rdna4 && DKQ == 512 && DV == 512 && ncols == 32) return fattn_mma_config(256, 1, 64, 96, 64, 64, 1, false);`
   Replaces the spilling `Q_in_reg=true` row (482 f16 / 942 q8_0 VGPR spills ->
   41 / 73; op perf head-512 GQA-8 f16 4096x16384: 20.87 -> 41.59 TFLOPS vs Vulkan
   42.95). Default-mask prefill: pp8192 4332 -> 4947, d16384 2419 -> 3629,
   d65536 1069 -> 1919 t/s. With `LLAMA_KQ_MASK_DERIVED=0` (packed mask):
   pp8192 5807, d16384 3921, d65536 2012 (Vulkan 5634 / 4126 / 2312).
2. **`ggml/src/ggml-cuda/mmvq-rdna.cuh`** — RDNA4 Q4_0 dense mmvq `nwarps=8` for
   widths 1..8 (was forced 1). Op `MUL_MAT q4_0 m=4096 n=1 k=14336` 41.78 -> 30.70 us
   (Vulkan 35.58).
3. **`ggml/src/ggml-cuda/mmvq-moe.cu`** — local Q4_0 MOE VDR=4 vec-dot
   (`vec_dot_q4_0_q8_1_moe`) and `rows_abreast` extended to RDNA4. Op
   `MUL_MAT_ID q4_0 n_mats=128 n_used=8 m=768 n=1 k=2048` 11.58 -> 8.55 us
   (Vulkan still 5.87 us — major remaining gap).

Measured end-to-end with the prototype:
- Prefill (default derived mask): pp512 4992, pp8192 4947, pp512/8192 @ d4096
  4281/4477, d16384 3532/3629, d65536 1942/1919.
- Decode: tg1024 @ d0 138.8 -> **148.4 t/s** (Vulkan 170.1); tg @ d65536
  110.9 -> **115.3 t/s** (Vulkan 124.8).

**Build caveat:** `build-rocm` was incrementally built for the prototype and the FA
header mtime was touched forward at handover. Run a full/clean `~/bin/build-llama-rocm`
before trusting any binary or gate result; verify all FA instances are rebuilt.

## Next work (priority order)

1. **MoE Q4_0 `MUL_MAT_ID`** is still ~45 % behind Vulkan. Revisit the
   one-warp-per-token workgroup shape (`mul_mat_vec_q_moe`); compare with Vulkan's
   `mul_mat_vec_moe.comp` layout (multiple subgroups / shared activation rows).
   Measure exact model shapes (gate_up `m=1408,k=2816`, down `m=2816,k=704`,
   `n_mats=128,n_used=8,n=1`) and judge against Vulkan at those shapes.
2. **Dense Q4_0 decode short-K / lm_head**: `nwarps=8` wastes ~31 % groups at
   `K=2816` (blocks=88), and the 262144-row lm_head may need a row-loop/grid cap
   plus rows-per-block tuning. Keep any Q4_0 nwarps choice band-uniform across
   widths 1..8 (GREEDY-PURITY width purity), or measure/record a proper exception.
3. **Derived kq mask overhead** is ~10-17 % prefill at shallow depth vs packed mask
   (`LLAMA_KQ_MASK_DERIVED=0`) because the derived path cannot use `cp_async`.
   Optimize it or decide a narrowly gated packed-mask preference without regressing
   the memory policy/issue #238.
4. **Head-512 depth residual** (~13 % at d65536 with packed mask) after Q-in-LDS:
   investigate long-KV memory/L2/block ordering and tuning; op compute is already
   near Vulkan (41.6 vs 43 TFLOPS). Do not flatten kernels without op-level A/B.

## Required validation before any delivery fold

- Full rebuild of the set on `gemma4-perf-exp`, then targeted
  `test-backend-ops` correctness for FA head-512, Q4_0 `MUL_MAT`, Q4_0 `MUL_MAT_ID`,
  and `test-logits-width-probe` (Q4_0 band purity).
- Same-seed greedy text / prefill-logit gate (`gate-prefill-logits.sh`) for any
  numeric-order change; whole-set release gates per `AGENTS.md` only when folding.
- Do not create/modify `TODO` items or delivery patch blocks without maintainer
  approval; report findings before delivery-affecting commits. Never push to
  upstream `ggml-org/llama.cpp`; only personal fork/delivery repo.

## Session 2 state (2026-12-29)

Experimental commit amended to **`862df6c94`** (same branch `gemma4-perf-exp`); snapshot
`gemma4-26b-perf.patch` sha256 `021347fcd02693a1db727533eb1d360890380183a65fe6b9fe47d0ef2f90c374`.
See `README.md` "Session 2 continuation" for op/model numbers and validation:
- MoE Q4_0 lean kernel + shared rows-abreast activation reuse (correct interleaved u layout);
  `MUL_MAT_ID` Q4_0 146/146 PASS.
- Dense Q4_0 RDNA4 nwarps 6 short-K / 8 long-K + rpb4 short-K branch; `MUL_MAT` Q4_0
  131/131 PASS; `test-logits-width-probe` on the Gemma4 model PASS worst maxdiff 0.
- Final ROCm `-r 1`: pp512 5073, pp8192 4948, tg d0 151.6 t/s; d64K 118.4 t/s.
  Packed mask (`LLAMA_KQ_MASK_DERIVED=0`, prefill unchanged) removes the shallow pp8192 gap
  (5534/4097 vs Vulkan 5559/4124 at d0/d16K) but not the deep head-512 residual (2046 vs 2293).
- Next: prefilled derived-mask hoist/skip or gated packed-mask decision; head-512 long-KV
  q8_0 prefill; down-MoE K=704 lane utilisation / 64-wide layout gap; ~0.7 ms/token kernel
  dispatch gap. Full clean rebuild and release/numeric gates still owed before any fold.


## Session 3 state (2026-12-29)

Experimental commit amended to **`914251a19`** (same branch `gemma4-perf-exp`); snapshot
`gemma4-26b-perf.patch` sha256 `5951ad75f960a9722aaff9d774b661d6cd544d1a323602ab433cb15e1992a5cd`.
See `README.md` "Session 3 continuation" for the full numbers and rejected experiments.

- **Derived-mask prefill fixed**: preloaded per-CTA `tok_lo/tok_hi` in shared, `int2` `cell_pos`, and
  RDNA4 per-query-tile classification skips fully-visible mask loader+add and fully-masked KV tiles.
  Full user command now: pp8192 **5732 / 5156 / 4064 / 1989** at d0/d4K/d16K/d64K vs Vulkan
  **5558 / 5094 / 4099 / 2290** (+3.1 % / +1.2 % / -0.8 % / -13.2 %); pp512 5203 / 4165 / 3352 / 1918
  vs 5463 / 4400 / 3622 / 2143 (-4.8 / -5.4 / -7.5 / -10.5 %).
- **Head-512 row** tuned `K2=V2=64` (op fullmask 28.05 -> 29.13 TFLOPS, scratch 336 -> 272 B).  Deep gap
  root-caused: ROCm fullmask q8_0 head-512 44.5 TFLOPS at kv16K but 29.1 at kv65K vs Vulkan 42.5
  sustained, i.e. synchronous K/V load latency once KV exceeds L2; fetch-ahead and occupancy variants
  regressed and were reverted.
- Validation: derived FA **47/47 PASS**, head-512 q8_0 **3/3 PASS**, derived vs packed greedy text
  identical; final clean rebuild and release/numeric gates still owed before any fold.
- Decode unchanged this session (tg d0 151.7 vs Vulkan 170.2).  Next: structural head-512 deep fix,
  pp512 short-query gap, then decode.


## Session 4 state (2026-12-30) — promotion CANCELLED; exact candidate ready

- **Do not promote the original prototype or `exact-combo-r695.patch` as an exact default.**  The prototype
  has non-exact numeric changes; the original exact combo's head-512 `Q_in_reg=false` row is exact but
  regresses deep prefill (pp8192 @ d65536 666.8 vs r695 1061.9).
- Root-cause fixed in `gemma4-exact-candidate` (`bc5712624`, snapshot
  `wip/gemma4-26b-perf/exact-decode-r695.patch`, sha256
  `7f3e3c6706590c881a2e4cb1e742bd4e9fc66f14410bc7850bb0358b5761a928`): the derived-mask shared
  `tok_lo/tok_hi/bounds` preload must run **after** `Q_B` is loaded from `tile_Q` (for `Q_in_reg=true`,
  `tile_K` aliases `tile_Q` and the tail lies inside the `tile_Q` allocation).  Baseline head-512 row is
  restored (`Q_in_reg=true`), dense Q4_0 uses rpb 8 for `nrows >= 4096`, and an exact VDR-2 lean MoE
  kernel replaces the generic `mul_mat_vec_q_moe` for resident F32 gate_up/down decode.
- Candidate full Google benchmark in README Session 4: d0 tg 142.85 t/s (+4.6 % vs r695 baseline
  136.54; d4096 135.31 +6.9 %; d16384 129.25 +3.6 %; d65536 111.92 +1.8 %); pp8192 5044.8 d0 / 4154.8
  d4096 / 2740.0 d16384 / 1146.8 d65536 (beats r695 everywhere, still behind Vulkan, deep gap ~50 %
  because exact baseline head-512 row is slow).
- Gates: calibrated Google prefill+decode 0.000000/100.000 % PASS; Unsloth moved-path prefill+decode
  0.000000/100.000 % PASS; Q4_0 MUL_MAT 131/131, MUL_MAT_ID 146/146; FA derived 47/47, hsk512 73/73;
  width probe PASS maxdiff 0; greedy text identical to r695 (`f6d00647c9c7`, 149 chars).
- FA occupancy-only knob tested (occupancy=1, same row): mixed ±1.5 %, not kept.  Non-exact fast
  head-512 row / dense split-K nwarps need opt-in or maintainer numeric exception — not default.
- Nothing in `patches/`, no block/TODO/default change; promotion/release/archive remain cancelled
  pending maintainer review (the remaining deep-prefill structural work stays in parked
  `archive/work/fa-longkv-prefill/`).

## Next-session prompt (2026-12-30) — rebase, promote as r697, archive

Repo: /home/stew675/llama-cpp-rdna-boosts. Fork: /home/stew675/llama.cpp (branch
`gemma4-exact-candidate`, `bc5712624`, clean; `build-rocm` built from it). Model:
`/llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf`; Unsloth moved path under
`Unsloth-do-not-use/`; Vulkan reference `~/vanilla/llama.cpp/build-vulkan` (stock upstream
`96585a55b`; performance reference only, different backend/reduction order, not a bit-exact
oracle); corpus `prompts/fa-family-switch-gemma4-26B-A4B.txt`; ROCm build via
`~/bin/build-llama-rocm`.

Read first: AGENTS.md, INVARIANTS.md, GREEDY-PURITY.md, scripts/numeric-defaults.tsv,
`wip/gemma4-26b-perf/README.md` (Session 4), this HANDOVER, `archive/work/fa-longkv-prefill/README.md`
(parked; do NOT start or modify it), `release.json`, `MANIFESTS.md`, `WORKLOG.md`,
`patches/README.md`, `scripts/fold-into-blocks.py`, `scripts/make-release.sh`,
`scripts/fork-refresh.sh`.

Maintainer direction:
1. Fetch fresh `origin/main` (SSH publickey failed last session; HTTPS + `gh` auth worked).
   Inspect the latest release/base and rebase the campaign branch onto it.
2. Promote the exact campaign candidate as the next release, **r697** (verify next revision from
   release tags using `git tag --list 'v*-r*' | sed 's/.*-r//' | sort -n | tail -1`; never
   `sort -V` on full tags). This prompt authorizes the r697 promotion/release; still ask before
   any NEW delivery block / renumbering / TODO / default-policy decision outside this exact
   candidate. Rebase/fold with `scripts/fold-into-blocks.py`, never `recut-chain.py` for a
   campaign fold; determine block ownership from patch line ownership and stop to ask if a new
   block is required.
3. Use the exact candidate only: snapshot
   `wip/gemma4-26b-perf/exact-decode-r695.patch`
   (sha256 `7f3e3c6706590c881a2e4cb1e742bd4e9fc66f14410bc7850bb0358b5761a928`, vs r695 tip
   `6a9d56576`; parent r695). The old `exact-combo-r695.patch` has the deep-prefill cliff — do
   NOT fold it. Candidate = FA derived-mask preload/int2/tile-skip with the Session 4
   post-`Q_B`-load shared-tail fix, baseline head-512 `Q_in_reg=true` row, dense Q4_0 rpb=8 for
   `nrows>=4096`, MoE Q4_0 RDNA4 `rows_abreast` + exact VDR-2 lean kernel. Do NOT include the
   non-exact prototype FA fast row or dense split-K nwarps.
4. Calibrated bases under `~/.cache/rdna-boosts/gates/gemma4-26b/`: Google
   `r695-google-indomain-prefill-q8.kld` / `...-decode-q8-ub8.kld`; Unsloth moved-path
   `r695-indomain-*.kld` (`--allow-base-mismatch` only for the moved path). Raw wikitext PPL is
   unusable for Gemma4-IT; use the in-domain corpus at ctx 2048. If the newer upstream base
   changes logits, verify/re-record in-domain calibrated bases from the new clean baseline
   before folding.
5. Validate the folded tree with the full r697 release ladder per MANIFESTS/AGENTS: validate-set,
   whole-set clean build, check-shlib-symbols, check-gpu-faults, canonical gate-prefill-logits,
   coherence/greedy gates, Q4_0 MUL_MAT 131/131, MUL_MAT_ID 146/146, FA derived 47/47, FA
   hsk=512 73/73, `test-logits-width-probe` PASS maxdiff 0, and calibrated Google + Unsloth
   prefill/decode gates at 0.000000/100.000%. Update records (`patches/README.md`, `release.json`
   via `make-release.sh`, `WORKLOG.md` dated entry, numeric-defaults if required).
6. Release r697: `make-release.sh`, `fork-refresh.sh --build --gates --push` to personal fork
   only (never upstream), tag/release, off-host container build via radiance watcher, then
   `scripts/build-containers.sh --verify-only`. Do not run full both-ROCm-line container build
   on the primary box during release.
7. Archive: move `wip/gemma4-26b-perf/` to `archive/work/gemma4-26b-perf/` with no stub, update
   `wip/CAMPAIGNS.md` and old paths per AGENTS, leave `archive/work/fa-longkv-prefill/` parked and
   untouched. Record release/archive in WORKLOG; report remaining deep-prefill structural gap
   as a separate follow-up only if the maintainer asks (no new TODO without approval).

Do not: push upstream; edit/delete calibrated bases silently; apply/start `archive/work/fa-longkv-prefill`;
introduce non-exact default arithmetic; create/renumber blocks or TODO items without asking;
hand-edit patches/release.json hashes.
